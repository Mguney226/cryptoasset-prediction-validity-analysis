"""Public Coinbase Advanced Trade endpoints. No auth needed for SPOT data."""
from __future__ import annotations

import time
from dataclasses import dataclass

import httpx

BASE = "https://api.coinbase.com/api/v3/brokerage"
PERIOD_SECONDS = 900       # 15 minutes
MINUTE_SECONDS = 60


@dataclass(frozen=True)
class Candle:
    start: int  # unix epoch seconds — period start
    open: float
    high: float
    low: float
    close: float
    volume: float


class CoinbaseSpot:
    """Tiny async client for spot price + 15-min candles."""

    def __init__(self, product_id: str = "BTC-USD", timeout: float = 10.0):
        self.product_id = product_id
        self._client = httpx.AsyncClient(timeout=timeout)

    async def aclose(self) -> None:
        await self._client.aclose()

    async def get_spot_price(self) -> float:
        r = await self._client.get(f"{BASE}/market/products/{self.product_id}")
        r.raise_for_status()
        return float(r.json()["price"])

    async def _get_candles(
        self, granularity: str, period_seconds: int, limit: int
    ) -> list[Candle]:
        end = int(time.time())
        start = end - (limit + 4) * period_seconds
        r = await self._client.get(
            f"{BASE}/market/products/{self.product_id}/candles",
            params={"start": start, "end": end, "granularity": granularity},
        )
        r.raise_for_status()
        candles = [
            Candle(
                start=int(c["start"]),
                open=float(c["open"]),
                high=float(c["high"]),
                low=float(c["low"]),
                close=float(c["close"]),
                volume=float(c["volume"]),
            )
            for c in r.json().get("candles", [])
        ]
        candles.sort(key=lambda c: c.start)
        return candles[-limit:]

    async def get_15min_candles(self, limit: int = 24) -> list[Candle]:
        return await self._get_candles("FIFTEEN_MINUTE", PERIOD_SECONDS, limit)

    async def get_1min_candles(self, limit: int = 10) -> list[Candle]:
        return await self._get_candles("ONE_MINUTE", MINUTE_SECONDS, limit)

    async def get_candles_range(
        self, granularity: str, period_seconds: int, start_ts: int, end_ts: int
    ) -> list[Candle]:
        """Fetch all candles in [start_ts, end_ts), chunked because Coinbase
        caps responses at ~350 candles per call."""
        chunk = 300 * period_seconds
        out: list[Candle] = []
        cur = start_ts
        while cur < end_ts:
            chunk_end = min(cur + chunk, end_ts)
            r = await self._client.get(
                f"{BASE}/market/products/{self.product_id}/candles",
                params={"start": cur, "end": chunk_end, "granularity": granularity},
            )
            r.raise_for_status()
            for c in r.json().get("candles", []):
                out.append(
                    Candle(
                        start=int(c["start"]),
                        open=float(c["open"]),
                        high=float(c["high"]),
                        low=float(c["low"]),
                        close=float(c["close"]),
                        volume=float(c["volume"]),
                    )
                )
            cur = chunk_end
        out.sort(key=lambda c: c.start)
        # Dedupe in case chunks overlap.
        seen: set[int] = set()
        deduped: list[Candle] = []
        for c in out:
            if c.start not in seen:
                seen.add(c.start)
                deduped.append(c)
        return deduped


def completed_only(candles: list[Candle], period_seconds: int) -> list[Candle]:
    """Drop the in-progress candle (one whose period hasn't ended yet)."""
    now = int(time.time())
    return [c for c in candles if c.start + period_seconds <= now]
