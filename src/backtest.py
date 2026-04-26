"""Replay the predictor over a historical window and A/B compare two models.

Models:
  - BaselineThreshold:  current TUI logic (OVER iff direction_ratio > 0.5)
  - LogisticModel:      4-feature logistic regression — direction, magnitude,
                        volume imbalance, range

Resolution: Chainlink BTC/USD on Polygon (what Polymarket resolves on).

Run:
  python -m src.backtest --hours 48 --train-frac 0.7
"""
from __future__ import annotations

import argparse
import asyncio
import bisect
import time
from collections import Counter
from datetime import datetime, timezone

from .chainlink import ChainlinkAggregator, ChainlinkRound
from .coinbase import CoinbaseSpot
from .predictor import (
    BaselineThreshold,
    FEATURE_NAMES,
    LogisticModel,
    Sample,
    compute_features,
    evaluate,
)
from .tui import (
    LOCK_SECONDS_REMAINING,
    PERIOD_SECONDS,
    SHORT_PREDICT_MINUTES,
)


async def collect_chainlink_rounds(
    chainlink: ChainlinkAggregator,
    earliest_unix: int,
    concurrency: int = 12,
) -> list[ChainlinkRound]:
    """Find the round bracketing earliest_unix via exponential search, then fetch
    every round in [earliest_id, latest_id] in parallel batches."""
    latest = await chainlink.latest_round()
    earliest = await chainlink.get_round_at(earliest_unix)
    round_ids = list(range(earliest.round_id, latest.round_id + 1))
    total = len(round_ids)
    print(f"  range: {earliest.round_id} … {latest.round_id} ({total} rounds)")
    print(f"  fetching with concurrency={concurrency}…")

    sem = asyncio.Semaphore(concurrency)
    fetched = 0
    failed = 0
    progress_lock = asyncio.Lock()

    async def fetch_one(rid: int) -> ChainlinkRound | None:
        nonlocal fetched, failed
        async with sem:
            try:
                r = await chainlink.get_round(rid)
            except Exception:
                async with progress_lock:
                    failed += 1
                return None
            async with progress_lock:
                fetched += 1
                if (fetched + failed) % 500 == 0:
                    print(f"    {fetched + failed}/{total}  ({failed} failed)")
            return r if r.updated_at > 0 else None

    results = await asyncio.gather(*(fetch_one(rid) for rid in round_ids))
    rounds = [r for r in results if r is not None]
    rounds.sort(key=lambda r: r.updated_at)
    print(f"  fetched {len(rounds)} rounds  ({failed} failed)")
    return rounds


def round_at(rounds: list[ChainlinkRound], target_unix: int) -> ChainlinkRound | None:
    timestamps = [r.updated_at for r in rounds]
    idx = bisect.bisect_right(timestamps, target_unix) - 1
    return rounds[idx] if idx >= 0 else None


def build_samples(
    boundaries: list[int],
    candles_by_ts: dict,
    rounds: list[ChainlinkRound],
) -> tuple[list[Sample], Counter]:
    samples: list[Sample] = []
    skipped: Counter = Counter()
    for boundary in boundaries:
        period_end = boundary + PERIOD_SECONDS
        lock_ts = boundary + (PERIOD_SECONDS - LOCK_SECONDS_REMAINING)
        starts = [
            lock_ts - (SHORT_PREDICT_MINUTES - i) * 60
            for i in range(SHORT_PREDICT_MINUTES)
        ]
        window = [candles_by_ts.get(ts) for ts in starts]
        if any(c is None for c in window):
            skipped["missing_candles"] += 1
            continue
        cl_start = round_at(rounds, boundary)
        cl_lock = round_at(rounds, lock_ts)
        cl_end = round_at(rounds, period_end)
        if cl_start is None or cl_lock is None or cl_end is None:
            skipped["missing_chainlink"] += 1
            continue
        s = Sample(
            closes=[c.close for c in window],
            volumes=[c.volume for c in window],
            highs=[c.high for c in window],
            lows=[c.low for c in window],
            reference=cl_start.price,
            cl_at_lock=cl_lock.price,
            actual_close=cl_end.price,
            boundary_unix=boundary,
        )
        s.features = compute_features(s)
        samples.append(s)
    return samples, skipped


# --- Diagnostic evaluations -----------------------------------------------


def evaluate_naive_pred(samples: list[Sample]) -> dict:
    """Trivial baseline: predict full-period sign from sign of move-to-lock."""
    if not samples:
        return {"total": 0}
    correct = sum(1 for s in samples if s.naive_pred == s.label)
    return {"total": len(samples), "hits": correct,
            "hit_rate": correct / len(samples)}


def evaluate_residual_naive(samples: list[Sample]) -> dict:
    """Does momentum continue? Naive_pred direction-to-lock vs actual residual.
    A high score here would mean the model can ride the existing move; chance
    means residual is unpredictable from realized direction alone."""
    if not samples:
        return {"total": 0}
    correct = sum(1 for s in samples if s.naive_pred == s.residual_label)
    return {"total": len(samples), "hits": correct,
            "hit_rate": correct / len(samples)}


def evaluate_residual_logistic(
    train: list[Sample], test: list[Sample]
) -> tuple[dict, LogisticModel]:
    """Train logistic on the residual label only — the 5 minutes after lock."""
    model = LogisticModel(label_attr="residual_label")
    model.fit(train)
    correct = 0
    for s in test:
        p = model.predict_proba(s)
        predicted = 1 if p >= 0.5 else 0
        if predicted == s.residual_label:
            correct += 1
    return (
        {"total": len(test), "hits": correct,
         "hit_rate": correct / len(test) if test else 0},
        model,
    )


def walk_forward(
    samples: list[Sample],
    train_periods: int = 480,   # 5 days of 96 periods
    test_periods: int = 96,     # 1 day
) -> dict:
    """Rolling-window CV. Samples assumed sorted by boundary_unix."""
    if len(samples) < train_periods + test_periods:
        return {"folds": 0, "total": 0, "hits": 0, "hit_rate": 0,
                "skipped_reason": "insufficient_data"}
    folds = []
    start = train_periods
    while start + test_periods <= len(samples):
        train = samples[start - train_periods : start]
        test = samples[start : start + test_periods]
        m = LogisticModel(label_attr="label")
        m.fit(train)
        h = sum(1 for s in test if (1 if m.predict_proba(s) >= 0.5 else 0) == s.label)
        folds.append((h, len(test)))
        start += test_periods
    total = sum(n for _, n in folds)
    hits = sum(h for h, _ in folds)
    return {"folds": len(folds), "total": total, "hits": hits,
            "hit_rate": hits / total if total else 0}


def regime_split(samples: list[Sample]) -> dict:
    """Bucket test samples by absolute realized move (small vs large).
    Reports baseline-logistic hit rate per bucket so we can see whether the
    model only 'works' on big moves where direction is already determined."""
    if not samples:
        return {}
    moves = [(abs(s.actual_close - s.reference), s) for s in samples]
    moves.sort(key=lambda x: x[0])
    median_move = moves[len(moves) // 2][0]

    def correct_baseline(s: Sample) -> int:
        # Threshold-on-direction_ratio prediction (matches BaselineThreshold).
        p = s.features["direction_ratio"]
        predicted = 1 if p >= 0.5 else 0
        return 1 if predicted == s.label else 0

    small = [s for m, s in moves if m < median_move]
    large = [s for m, s in moves if m >= median_move]
    out = {}
    for name, bucket in [("small_move", small), ("large_move", large)]:
        if bucket:
            hits = sum(correct_baseline(s) for s in bucket)
            out[name] = {
                "total": len(bucket),
                "hits": hits,
                "hit_rate": hits / len(bucket),
                "median_abs_move": median_move,
            }
    return out


def print_report(name: str, stats: dict) -> None:
    if not stats.get("total"):
        print(f"  {name}: no data")
        return
    hr = stats["hit_rate"] * 100
    print(f"  {name}:")
    print(f"    overall:   {stats['hits']}/{stats['total']} = {hr:.1f}%")
    for direction, (h, n) in stats["by_predicted"].items():
        print(f"    {direction:<5}:     {h}/{n}{' = ' + format(h/n*100, '.1f') + '%' if n else ''}")
    print(f"    by predicted-probability bucket:")
    bucket_labels = {
        (0.00, 0.15): "STRONG UNDER",
        (0.15, 0.30): "UNDER       ",
        (0.30, 0.50): "lean UNDER  ",
        (0.50, 0.70): "lean OVER   ",
        (0.70, 0.85): "OVER        ",
        (0.85, 1.01): "STRONG OVER ",
    }
    for b, (h, n) in stats["by_bucket"].items():
        label = bucket_labels.get(b, str(b))
        print(f"      {label}  [{b[0]:.2f}, {b[1]:.2f}):  {h}/{n} = {h/n*100:5.1f}%")


async def run_backtest(hours: float, train_frac: float) -> None:
    end_ts = (int(time.time()) // PERIOD_SECONDS) * PERIOD_SECONDS
    start_ts = end_ts - int(hours * 3600)
    start_ts = (start_ts // PERIOD_SECONDS) * PERIOD_SECONDS

    print(
        f"Backtest window: {datetime.fromtimestamp(start_ts, tz=timezone.utc)}"
        f"  →  {datetime.fromtimestamp(end_ts, tz=timezone.utc)}"
    )
    n_periods = (end_ts - start_ts) // PERIOD_SECONDS
    print(f"  {n_periods} fifteen-minute periods, train_frac={train_frac}\n")

    coinbase = CoinbaseSpot()
    chainlink = ChainlinkAggregator()
    try:
        candle_start = start_ts - SHORT_PREDICT_MINUTES * 60
        print(f"Fetching Coinbase 1-min candles…")
        candles = await coinbase.get_candles_range(
            "ONE_MINUTE", 60, candle_start, end_ts
        )
        candles_by_ts = {c.start: c for c in candles}
        print(f"  got {len(candles)} candles")

        print(f"\nWalking back through Chainlink rounds…")
        rounds = await collect_chainlink_rounds(chainlink, candle_start)
        print(f"  collected {len(rounds)} Chainlink rounds")

        boundaries = list(range(start_ts, end_ts, PERIOD_SECONDS))
        samples, skipped = build_samples(boundaries, candles_by_ts, rounds)
        print(f"\nBuilt {len(samples)} samples (skipped {sum(skipped.values())} {dict(skipped)})")

        # Train / test split — chronological (no leakage).
        n_train = int(len(samples) * train_frac)
        train_samples = samples[:n_train]
        test_samples = samples[n_train:]
        print(f"  train={len(train_samples)}  test={len(test_samples)}")

        # Outcome distribution sanity check.
        actuals = Counter(s.actual_direction for s in samples)
        print(f"  actual outcomes overall: {dict(actuals)}")

        # ---- THE DIAGNOSTIC: naive_pred baseline ----
        # Brownian motion null hypothesis: at lock = 2/3 of the way through,
        # P(sign(W₁₀) = sign(W₁₅)) = 0.5 + arcsin(√(2/3))/π ≈ 80.4%.
        # If naive_pred ≥ logistic, our "model" has no demonstrated edge.
        naive_full = evaluate_naive_pred(samples)
        naive_test = evaluate_naive_pred(test_samples)
        residual_naive_test = evaluate_residual_naive(test_samples)

        # ---- Train + evaluate baseline (whole-period label) ----
        baseline = BaselineThreshold()
        baseline.fit(train_samples)
        baseline_test = evaluate(baseline, test_samples)

        # ---- Train + evaluate logistic (whole-period label) ----
        logistic = LogisticModel(label_attr="label")
        logistic.fit(train_samples)
        logistic_test = evaluate(logistic, test_samples)

        # ---- Train + evaluate logistic on RESIDUAL label (the diagnostic) ----
        residual_test, residual_model = evaluate_residual_logistic(
            train_samples, test_samples
        )

        # ---- Walk-forward (the chronological 70/30 sanity check) ----
        wf = walk_forward(samples)

        # ---- Regime split ----
        regimes = regime_split(test_samples)

        # ============== REPORTS ==============
        print("\n" + "=" * 70)
        print("DIAGNOSTIC — naive_pred baseline (THE test)")
        print("=" * 70)
        print(f"  Brownian motion null at 10/15: ~80.4%")
        print(f"  naive_pred (full backtest):    {naive_full['hits']}/{naive_full['total']} = {naive_full['hit_rate']*100:.1f}%")
        print(f"  naive_pred (test set only):    {naive_test['hits']}/{naive_test['total']} = {naive_test['hit_rate']*100:.1f}%")
        print(
            f"  naive_pred → residual match:   {residual_naive_test['hits']}/{residual_naive_test['total']} = "
            f"{residual_naive_test['hit_rate']*100:.1f}%   (does momentum continue post-lock?)"
        )

        print("\n" + "=" * 70)
        print("WHOLE-PERIOD LABEL — what the prior 72.3% number was")
        print("=" * 70)
        print_report("baseline", baseline_test)
        print_report("logistic", logistic_test)
        print(f"\n  logistic coefficients:")
        for name, coef in logistic.coefficients().items():
            sign = "+" if coef >= 0 else ""
            print(f"    {name:<20s} {sign}{coef:.4f}")

        print("\n" + "=" * 70)
        print("RESIDUAL LABEL — predicting only the post-lock 5 min")
        print("=" * 70)
        print(f"  residual logistic: {residual_test['hits']}/{residual_test['total']} = "
              f"{residual_test['hit_rate']*100:.1f}%")
        print(f"  (chance = 50%; >55% would suggest features have skill on the unknown portion)")
        print(f"\n  residual logistic coefficients:")
        for name, coef in residual_model.coefficients().items():
            sign = "+" if coef >= 0 else ""
            print(f"    {name:<20s} {sign}{coef:.4f}")

        print("\n" + "=" * 70)
        print("WALK-FORWARD (5-day train / 1-day test, rolling)")
        print("=" * 70)
        if wf.get("skipped_reason"):
            print(f"  skipped: {wf['skipped_reason']}")
        else:
            print(f"  folds:        {wf['folds']}")
            print(f"  total preds:  {wf['total']}")
            print(f"  hit rate:     {wf['hits']}/{wf['total']} = {wf['hit_rate']*100:.1f}%")

        print("\n" + "=" * 70)
        print("REGIME SPLIT (test set, baseline-threshold predictor)")
        print("=" * 70)
        for k, v in regimes.items():
            print(f"  {k:<14}: {v['hits']}/{v['total']} = {v['hit_rate']*100:.1f}%")
        if regimes:
            print(f"  median |move|: ${list(regimes.values())[0]['median_abs_move']:.2f}")

        # ============== VERDICT ==============
        print("\n" + "=" * 70)
        print("VERDICT")
        print("=" * 70)
        nv = naive_test["hit_rate"]
        lg = logistic_test["hit_rate"]
        rl = residual_test["hit_rate"]
        print(f"  naive_pred (test):           {nv*100:.1f}%")
        print(f"  whole-period logistic:       {lg*100:.1f}%")
        print(f"  residual logistic (test):    {rl*100:.1f}%")
        print()
        if nv >= lg - 0.005:
            print("  → naive_pred ≥ logistic. NO DEMONSTRATED EDGE beyond observing realized state.")
            print("    The prior 72.3% number is a clock, not a model.")
            if rl < 0.55:
                print(f"    Residual logistic at {rl*100:.1f}% confirms: features add no skill on the unknown portion.")
            print("    Path forward: collect Polymarket orderbook history; without it, no further model work.")
        elif rl > 0.55:
            print(f"  → logistic ({lg*100:.1f}%) > naive ({nv*100:.1f}%) AND residual logistic ({rl*100:.1f}%) > 55%.")
            print("    Real edge plausible. Continue, but next priority is orderbook collection")
            print("    to measure your_prob - market_prob spread.")
        else:
            print("  → Mixed/marginal. Logistic may add small lift but residual model is at chance.")
            print("    Run on more historical windows before committing further work.")
    finally:
        await coinbase.aclose()
        await chainlink.aclose()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hours", type=float, default=48,
                        help="hours of history to backtest")
    parser.add_argument("--train-frac", type=float, default=0.7,
                        help="fraction of samples for training (rest is test, chronological)")
    args = parser.parse_args()
    asyncio.run(run_backtest(args.hours, args.train_frac))


if __name__ == "__main__":
    main()
