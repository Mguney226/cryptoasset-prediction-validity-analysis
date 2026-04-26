"""Chainlink price feed reader via plain JSON-RPC.

Polymarket's BTC up/down markets resolve on Chainlink BTC/USD on Polygon, which
aggregates prices across multiple exchanges and updates on a heartbeat or
deviation threshold. This module reads it directly — no Web3 dependency, just
httpx and ABI-decoded `eth_call` results.

Robustness: rotates across multiple public RPCs and retries with exponential
backoff so backtests over thousands of rounds can complete despite per-IP
rate limits on free endpoints.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass

import httpx

# BTC/USD aggregator on Polygon mainnet — see chain.link/data-feeds/polygon
BTC_USD_AGGREGATOR = "0xc907E116054Ad103354f2D350FD2514433D57F6f"
BTC_USD_DECIMALS = 8

# Function selectors (first 4 bytes of keccak256(signature)).
LATEST_ROUND_SELECTOR = "0xfeaf968c"   # latestRoundData()
GET_ROUND_DATA_SELECTOR = "0x9a6fc8f5" # getRoundData(uint80)

# Free public Polygon RPCs that work without a key. First one is the default.
DEFAULT_RPCS = (
    "https://polygon.publicnode.com",
    "https://polygon-bor-rpc.publicnode.com",
    "https://polygon.drpc.org",
)


@dataclass(frozen=True)
class ChainlinkRound:
    round_id: int
    price: float        # already divided by 10**decimals
    started_at: int     # unix seconds
    updated_at: int     # unix seconds
    answered_in_round: int


class ChainlinkAggregator:
    def __init__(
        self,
        rpc_urls: tuple[str, ...] | str = DEFAULT_RPCS,
        aggregator: str = BTC_USD_AGGREGATOR,
        decimals: int = BTC_USD_DECIMALS,
        timeout: float = 8.0,
        max_retries: int = 6,
    ):
        if isinstance(rpc_urls, str):
            rpc_urls = (rpc_urls,)
        self.rpc_urls = list(rpc_urls)
        self.aggregator = aggregator
        self.decimals = decimals
        self.max_retries = max_retries
        self._rpc_idx = 0
        self._client = httpx.AsyncClient(timeout=timeout)

    async def aclose(self) -> None:
        await self._client.aclose()

    @property
    def rpc_url(self) -> str:
        return self.rpc_urls[self._rpc_idx]

    def _rotate(self) -> None:
        self._rpc_idx = (self._rpc_idx + 1) % len(self.rpc_urls)

    async def _eth_call(self, data: str) -> str:
        payload = {
            "jsonrpc": "2.0",
            "method": "eth_call",
            "params": [{"to": self.aggregator, "data": data}, "latest"],
            "id": 1,
        }
        last_err: str | None = None
        for attempt in range(self.max_retries):
            url = self.rpc_url
            try:
                r = await self._client.post(url, json=payload)
                if r.status_code == 429:
                    last_err = f"HTTP 429 from {url}"
                    self._rotate()
                elif r.is_error:
                    last_err = f"HTTP {r.status_code} from {url}: {r.text[:120]}"
                    self._rotate()
                else:
                    body = r.json()
                    err = body.get("error")
                    if err:
                        last_err = f"RPC error from {url}: {err}"
                        self._rotate()
                    elif not body.get("result"):
                        last_err = f"empty result from {url}: {body}"
                        self._rotate()
                    else:
                        return body["result"]
            except (httpx.HTTPError, httpx.RequestError) as e:
                last_err = f"transport error from {url}: {e!r}"
                self._rotate()
            await asyncio.sleep(min(0.25 * (2**attempt), 8.0))
        raise RuntimeError(
            f"_eth_call failed after {self.max_retries} attempts; last error: {last_err}"
        )

    async def latest_round(self) -> ChainlinkRound:
        return self._decode(await self._eth_call(LATEST_ROUND_SELECTOR))

    async def get_round(self, round_id: int) -> ChainlinkRound:
        # ABI: even though param is uint80, encoding pads to 32 bytes.
        encoded = f"{round_id:064x}"
        return self._decode(
            await self._eth_call(GET_ROUND_DATA_SELECTOR + encoded)
        )

    async def get_round_at(self, target_unix: int, max_steps: int = 30) -> ChainlinkRound:
        """Most recent round with updated_at <= target_unix.

        Exponential search backward (offsets 1, 2, 4, …) until we bracket the target,
        then binary search inside the bracket. ~log2(distance) RPC calls."""
        latest = await self.latest_round()
        if latest.updated_at <= target_unix:
            return latest

        cache: dict[int, ChainlinkRound] = {latest.round_id: latest}

        # Exponential phase: find smallest power-of-2 offset where at(latest - offset) <= target.
        offset = 1
        bracketed = False
        for _ in range(max_steps):
            rid = latest.round_id - offset
            if rid < 0:
                raise RuntimeError(f"round id underflow searching for {target_unix}")
            r = await self.get_round(rid)
            if r.updated_at == 0:
                raise RuntimeError(f"invalid round at id {rid}")
            cache[rid] = r
            if r.updated_at <= target_unix:
                bracketed = True
                break
            offset *= 2
        if not bracketed:
            raise RuntimeError(
                f"exponential search exceeded {max_steps} steps for target {target_unix}"
            )

        # Binary phase: refine inside [latest - offset, latest - offset/2].
        lo = latest.round_id - offset             # at(lo) <= target
        hi = latest.round_id - (offset // 2)      # at(hi) > target (or hi == latest)
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if mid in cache:
                r = cache[mid]
            else:
                r = await self.get_round(mid)
                if r.updated_at == 0:
                    raise RuntimeError(f"invalid round at id {mid}")
                cache[mid] = r
            if r.updated_at <= target_unix:
                lo = mid
            else:
                hi = mid
        return cache[lo]

    def _decode(self, data_hex: str) -> ChainlinkRound:
        h = data_hex[2:] if data_hex.startswith("0x") else data_hex
        if len(h) < 320:
            raise RuntimeError(f"unexpected response length {len(h)}: {h}")
        words = [h[i : i + 64] for i in range(0, 320, 64)]
        round_id = int(words[0], 16)
        answer = int(words[1], 16)
        # int256 — handle two's complement sign
        if answer >= 2**255:
            answer -= 2**256
        started_at = int(words[2], 16)
        updated_at = int(words[3], 16)
        answered_in_round = int(words[4], 16)
        price = answer / (10**self.decimals)
        return ChainlinkRound(round_id, price, started_at, updated_at, answered_in_round)
