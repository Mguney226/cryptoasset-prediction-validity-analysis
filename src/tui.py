"""BTC tracker TUI — Tab 1: live spot. Tab 2: 15-min closes + synthetic predictor."""
from __future__ import annotations

import math
import time
from collections import deque
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

from textual.app import App, ComposeResult
from textual.widgets import Footer, Header, Static, TabbedContent, TabPane

from .chainlink import ChainlinkAggregator, ChainlinkRound
from .coinbase import Candle, CoinbaseSpot, PERIOD_SECONDS, completed_only
from .store import Store

LOCAL_TZ = ZoneInfo("America/Los_Angeles")
TICK_INTERVAL = 1            # seconds between spot polls
CANDLE_REFRESH = 60          # seconds between 15-min candle refreshes
MINUTE_REFRESH = 30          # seconds between 1-min candle refreshes
CHAINLINK_REFRESH = 30       # seconds between Chainlink reads
WINDOW = 10                  # last N ticks tracked for above/below
HISTORY_ROWS = 16            # how many 15-min closes to show
PREDICT_MINUTES = 50         # medium-term predictor window (1-min closes)
HALFLIFE_MINUTES = 10        # medium-term EMA half-life
SHORT_PREDICT_MINUTES = 15   # short-term predictor window (matches the 15-min outcome)
SHORT_HALFLIFE_MINUTES = 5   # short-term EMA half-life
LOCK_SECONDS_REMAINING = 300 # commit a prediction when this many seconds remain in the period
DB_PATH = "data/poc.db"


def fmt_price(p: float | None) -> str:
    return f"${p:,.2f}" if p is not None else "—"


def period_start_utc(ts: datetime) -> datetime:
    minute = (ts.minute // 15) * 15
    return ts.replace(minute=minute, second=0, microsecond=0)


def to_local(ts: datetime) -> datetime:
    return ts.astimezone(LOCAL_TZ)


def _verdict(ratio_up: float) -> tuple[str, str]:
    """Map a weighted ratio to (verdict, color)."""
    if ratio_up >= 0.85:
        return "STRONG OVER", "green"
    if ratio_up >= 0.7:
        return "OVER", "green"
    if ratio_up > 0.5:
        return "lean OVER", "green"
    if ratio_up == 0.5:
        return "FLAT", "yellow"
    if ratio_up >= 0.3:
        return "lean UNDER", "red"
    if ratio_up >= 0.15:
        return "UNDER", "red"
    return "STRONG UNDER", "red"


def compute_prediction(
    closes: list[float], previous_close: float, halflife: float
) -> dict:
    """Compute EMA-weighted prediction stats from closes. No I/O, no rendering."""
    n = len(closes)
    above = below = equal = 0
    w_above = w_below = 0.0
    runs: list[tuple[str, int]] = []
    for i, cl in enumerate(closes):
        age = (n - 1) - i
        weight = math.pow(0.5, age / halflife)
        if cl > previous_close:
            d = "g"
            above += 1
            w_above += weight
        elif cl < previous_close:
            d = "r"
            below += 1
            w_below += weight
        else:
            d = "y"
            equal += 1
        if runs and runs[-1][0] == d:
            runs[-1] = (d, runs[-1][1] + 1)
        else:
            runs.append((d, 1))
    total = w_above + w_below
    return {
        "above": above,
        "below": below,
        "equal": equal,
        "ratio": w_above / total if total else 0.5,
        "runs": runs,
    }


def render_ema_prediction(
    title: str,
    closes: list[float],
    previous_close: float,
    halflife: float,
) -> list[str]:
    """Render an EMA-weighted predictor block. Returns lines (with trailing blank)."""
    if not closes:
        return []
    p = compute_prediction(closes, previous_close, halflife)
    verdict, vcolor = _verdict(p["ratio"])
    glyph = {"g": "▲", "r": "▼", "y": "·"}
    color = {"g": "green", "r": "red", "y": "yellow"}
    sparkline = "".join(
        f"[{color[d]}]{glyph[d] * cnt}[/{color[d]}]" for d, cnt in p["runs"]
    )
    return [
        f"[bold]{title}[/bold]",
        f"  [dim]oldest →[/dim] {sparkline} [dim]← newest[/dim]",
        f"  Counts:  [green]{p['above']} above[/green]   "
        f"[red]{p['below']} below[/red]   {p['equal']} equal",
        f"  Weighted ratio above:  [bold]{p['ratio'] * 100:.1f}%[/bold]   "
        f"Verdict:  [bold {vcolor}]{verdict}[/bold {vcolor}]",
        "",
    ]


class LivePane(Static):
    DEFAULT_CSS = """
    LivePane { content-align: center middle; padding: 2 4; }
    """

    def render_view(
        self,
        price: float | None,
        prev_price: float | None,
        last_update: datetime | None,
        poll_count: int,
        chainlink: ChainlinkRound | None,
        chainlink_error: str | None,
        error: str | None,
    ) -> None:
        if error:
            self.update(f"\n\n[bold red]error:[/bold red] {error}\n[dim]retrying every {TICK_INTERVAL}s…[/dim]")
            return
        if price is None:
            self.update("\n\n[dim]connecting…[/dim]")
            return
        ts = to_local(last_update).strftime("%H:%M:%S %Z") if last_update else "—"
        # tick-to-tick delta, colored
        if prev_price is not None and prev_price != price:
            delta = price - prev_price
            color = "green" if delta > 0 else "red"
            arrow = "▲" if delta > 0 else "▼"
            delta_line = f"[{color}]{arrow} {delta:+,.2f}[/{color}]"
        else:
            delta_line = "[dim]—[/dim]"

        # Chainlink block
        if chainlink is not None:
            cl_updated = datetime.fromtimestamp(chainlink.updated_at, tz=timezone.utc)
            age_sec = max(0, int((datetime.now(timezone.utc) - cl_updated).total_seconds()))
            am, asec = divmod(age_sec, 60)
            spread = price - chainlink.price
            spread_color = "green" if spread > 0 else "red" if spread < 0 else "dim"
            spread_str = f"[{spread_color}]{spread:+,.2f}[/{spread_color}]"
            chainlink_lines = (
                f"\n[bold]Chainlink[/bold] (Polygon BTC/USD — what Polymarket resolves on)\n"
                f"[bold cyan]    {fmt_price(chainlink.price)}    [/bold cyan]\n"
                f"[dim]updated {am}m {asec:02d}s ago  ·  spread (Coinbase − Chainlink): {spread_str}[/dim]\n"
            )
        elif chainlink_error:
            chainlink_lines = (
                f"\n[bold]Chainlink[/bold]\n"
                f"[red]error:[/red] [dim]{chainlink_error}[/dim]\n"
            )
        else:
            chainlink_lines = "\n[bold]Chainlink[/bold]\n[dim]connecting…[/dim]\n"

        self.update(
            f"\n[bold]Coinbase BTC-USD[/bold]\n"
            f"[bold green]    {fmt_price(price)}    [/bold green]\n"
            f"{delta_line}\n"
            f"[dim]last update: {ts}    polls: {poll_count}    interval: {TICK_INTERVAL}s[/dim]\n"
            f"{chainlink_lines}"
        )


class FifteenPane(Static):
    DEFAULT_CSS = """
    FifteenPane { padding: 1 2; }
    """

    def render_view(
        self,
        spot: float | None,
        recent_ticks: deque[float],
        candles: list[Candle],
        minute_candles: list[Candle],
        predictions: dict[str, dict],
        hit_rate: tuple[int, int],
        error: str | None,
    ) -> None:
        if error and not candles:
            self.update(f"[bold red]error:[/bold red] {error}")
            return

        completed_15m = completed_only(candles, PERIOD_SECONDS)
        previous_close = completed_15m[-1].close if completed_15m else None
        now = datetime.now(timezone.utc)
        cur_start = period_start_utc(now)
        cur_end = cur_start + timedelta(seconds=PERIOD_SECONDS)
        remaining = max(timedelta(0), cur_end - now)
        rem_min, rem_sec = divmod(int(remaining.total_seconds()), 60)
        cur_label = f"{to_local(cur_start):%H:%M} → {to_local(cur_end):%H:%M %Z}"

        lines: list[str] = []
        lines.append(f"[bold]Current period[/bold]   {cur_label}   "
                     f"([yellow]{rem_min}m {rem_sec:02d}s[/yellow] left)")
        lines.append(f"Previous close:  [bold]{fmt_price(previous_close)}[/bold]")
        lines.append(f"Current spot:    [bold]{fmt_price(spot)}[/bold]")
        lines.append("")

        if previous_close is not None and recent_ticks:
            above = sum(1 for p in recent_ticks if p > previous_close)
            below = sum(1 for p in recent_ticks if p < previous_close)
            equal = len(recent_ticks) - above - below
            total = len(recent_ticks)
            ratio_up = above / total if total else 0
            ratio_dn = below / total if total else 0
            if ratio_up >= 0.8:
                implied = "[bold green]STRONG UP[/bold green]"
            elif ratio_dn >= 0.8:
                implied = "[bold red]STRONG DOWN[/bold red]"
            elif above > below:
                implied = "[green]up[/green]"
            elif below > above:
                implied = "[red]down[/red]"
            else:
                implied = "flat"
            lines.append(f"[bold]Last {total} ticks vs previous close[/bold]")
            lines.append(
                f"  ↑ above:  [green]{above}[/green]   "
                f"↓ below:  [red]{below}[/red]   "
                f"= equal:  {equal}"
            )
            lines.append(f"  Implied:  {implied}")
        else:
            lines.append("[dim]Tracker warming up — need at least one candle and one tick.[/dim]")
        lines.append("")

        # 1-min EMA predictors — short window (15m) + medium window (50m).
        if previous_close is not None and minute_candles:
            completed_1m = completed_only(minute_candles, 60)
            short_closes = [c.close for c in completed_1m[-SHORT_PREDICT_MINUTES:]]
            med_closes = [c.close for c in completed_1m[-PREDICT_MINUTES:]]
            lines.extend(render_ema_prediction(
                f"Prediction (short, {len(short_closes)}m window)   "
                f"EMA, {SHORT_HALFLIFE_MINUTES}m half-life",
                short_closes,
                previous_close,
                SHORT_HALFLIFE_MINUTES,
            ))
            lines.extend(render_ema_prediction(
                f"Prediction (medium, {len(med_closes)}m window)   "
                f"EMA, {HALFLIFE_MINUTES}m half-life",
                med_closes,
                previous_close,
                HALFLIFE_MINUTES,
            ))

        lines.append("[bold]── 15-min close history ──[/bold]")
        rows = candles[-HISTORY_ROWS:]

        # Tally outcomes (each row vs the row before it, chronologically).
        over = under = flat = 0
        for i in range(1, len(rows)):
            d = rows[i].close - rows[i - 1].close
            if d > 0:
                over += 1
            elif d < 0:
                under += 1
            else:
                flat += 1
        summary_parts: list[str] = []
        if over + under + flat > 0:
            summary_parts.append(
                f"Last {over + under + flat}:   "
                f"[green]{over} OVER[/green]   "
                f"[red]{under} UNDER[/red]   "
                f"[dim]{flat} flat[/dim]"
            )
        hits, total = hit_rate
        if total > 0:
            pct = hits / total * 100
            color = "green" if pct >= 50 else "red"
            summary_parts.append(
                f"Predictions: [{color}]{hits} HIT[/{color}] / "
                f"[{color}]{total - hits} MISS[/{color}]   "
                f"([bold {color}]{pct:.1f}%[/bold {color}] hit rate)"
            )
        else:
            summary_parts.append("[dim]Predictions: none scored yet[/dim]")
        lines.extend(summary_parts)

        lines.append(
            f"[dim]{'Time':<14}{'Close':>14}{'Δ':>14}{'Δ%':>10}   Outcome   Predicted[/dim]"
        )
        for i in range(len(rows) - 1, -1, -1):
            c = rows[i]
            ts = datetime.fromtimestamp(c.start, tz=timezone.utc)
            label = to_local(ts).strftime("%H:%M %Z")
            if i == 0:
                change = "—"
                change_pct = "—"
                outcome = "[dim]—[/dim]"
            else:
                prev = rows[i - 1].close
                delta = c.close - prev
                pct = (delta / prev) * 100 if prev else 0
                if delta > 0:
                    color, label_o = "green", "OVER"
                elif delta < 0:
                    color, label_o = "red", "UNDER"
                else:
                    color, label_o = "dim", "FLAT"
                change = f"[{color}]{delta:+,.2f}[/{color}]"
                change_pct = f"[{color}]{pct:+.2f}%[/{color}]"
                outcome = f"[{color}]{label_o:<5}[/{color}]"

            # Lookup prediction for this period.
            pred = predictions.get(ts.isoformat())
            if pred is None:
                pred_cell = "[dim]—[/dim]"
            elif pred.get("hit") is None:
                pred_cell = (
                    f"[yellow]{pred['predicted_direction']:<5}[/yellow] [dim]…[/dim]"
                )
            else:
                pcolor = "green" if pred["hit"] else "red"
                mark = "✓" if pred["hit"] else "✗"
                pred_cell = (
                    f"[{pcolor}]{pred['predicted_direction']:<5}[/{pcolor}] "
                    f"[bold {pcolor}]{mark}[/bold {pcolor}]"
                )
            lines.append(
                f"{label:<14}{fmt_price(c.close):>14}{change:>14}"
                f"{change_pct:>10}   {outcome}    {pred_cell}"
            )

        if error:
            lines.append("")
            lines.append(f"[dim red]last fetch error: {error}[/dim red]")

        self.update("\n".join(lines))


class BTCTrackerApp(App):
    TITLE = "BTC Tracker"
    SUB_TITLE = "Coinbase spot · 15-min synthetic predictor"
    BINDINGS = [("q", "quit", "quit")]

    def __init__(self, product_id: str = "BTC-USD") -> None:
        super().__init__()
        self.client = CoinbaseSpot(product_id)
        self.chainlink = ChainlinkAggregator()
        self.store = Store(Path(DB_PATH))
        self.recent_ticks: deque[float] = deque(maxlen=WINDOW)
        self.candles: list[Candle] = []
        self.minute_candles: list[Candle] = []
        self.spot_price: float | None = None
        self.prev_spot_price: float | None = None
        self.last_update: datetime | None = None
        self.poll_count: int = 0
        self.chainlink_round: ChainlinkRound | None = None
        self.chainlink_error: str | None = None
        self.tick_error: str | None = None
        self.candle_error: str | None = None
        self.minute_error: str | None = None

    def compose(self) -> ComposeResult:
        yield Header()
        with TabbedContent(initial="live"):
            with TabPane("Live", id="live"):
                yield LivePane(id="live-pane")
            with TabPane("15-min", id="fifteen"):
                yield FifteenPane(id="fifteen-pane")
        yield Footer()

    async def on_mount(self) -> None:
        await self.refresh_candles()
        await self.refresh_minute_candles()
        await self.refresh_chainlink()
        await self.refresh_spot()
        self.set_interval(TICK_INTERVAL, self.refresh_spot)
        self.set_interval(CANDLE_REFRESH, self.refresh_candles)
        self.set_interval(MINUTE_REFRESH, self.refresh_minute_candles)
        self.set_interval(CHAINLINK_REFRESH, self.refresh_chainlink)
        self.set_interval(10.0, self.maybe_lock_prediction)
        self.set_interval(1.0, self.repaint)  # keep "X seconds left" counter live

    async def refresh_spot(self) -> None:
        try:
            price = await self.client.get_spot_price()
        except Exception as e:
            self.tick_error = repr(e)
            self.repaint()
            return
        self.tick_error = None
        self.prev_spot_price = self.spot_price
        self.spot_price = price
        self.last_update = datetime.now(timezone.utc)
        self.poll_count += 1
        self.recent_ticks.append(price)
        self.repaint()

    async def refresh_candles(self) -> None:
        try:
            self.candles = await self.client.get_15min_candles(limit=HISTORY_ROWS + 4)
            self.candle_error = None
        except Exception as e:
            self.candle_error = repr(e)
        await self.score_pending()
        self.repaint()

    async def score_pending(self) -> None:
        """For each unscored prediction whose period has ended, fetch the Chainlink
        end-of-period price and score it. This is what Polymarket actually resolves on."""
        now_ts = int(time.time())
        for pred in self.store.pending_predictions():
            period_start = datetime.fromisoformat(pred["period_start_ts"])
            end_ts = int(period_start.timestamp()) + PERIOD_SECONDS
            if end_ts > now_ts:
                continue  # period not yet ended
            try:
                cl_end = await self.chainlink.get_round_at(end_ts)
            except Exception:
                continue  # try again next refresh cycle
            self.store.score_prediction(period_start, cl_end.price)

    async def maybe_lock_prediction(self) -> None:
        """At the LOCK_SECONDS_REMAINING mark of the current period, commit a prediction.
        Reference price is the Chainlink reading at the period START — same source
        Polymarket resolves on."""
        now = datetime.now(timezone.utc)
        cur_start = period_start_utc(now)
        seconds_into = (now - cur_start).total_seconds()
        if seconds_into < (PERIOD_SECONDS - LOCK_SECONDS_REMAINING):
            return  # too early — haven't crossed the 5-min-remaining mark yet
        if self.store.has_prediction(cur_start):
            return  # already locked for this period
        completed_1m = completed_only(self.minute_candles, 60)
        if len(completed_1m) < 5:
            return
        try:
            cl_start = await self.chainlink.get_round_at(int(cur_start.timestamp()))
        except Exception:
            return  # can't lock without a reference; try again next tick
        previous_close = cl_start.price
        closes = [c.close for c in completed_1m[-SHORT_PREDICT_MINUTES:]]
        p = compute_prediction(closes, previous_close, SHORT_HALFLIFE_MINUTES)
        ratio = p["ratio"]
        if ratio == 0.5:
            return
        direction = "OVER" if ratio > 0.5 else "UNDER"
        self.store.record_prediction(
            cur_start, direction, ratio, previous_close, "short"
        )

    async def refresh_minute_candles(self) -> None:
        try:
            self.minute_candles = await self.client.get_1min_candles(limit=PREDICT_MINUTES + 10)
            self.minute_error = None
        except Exception as e:
            self.minute_error = repr(e)
        self.repaint()

    async def refresh_chainlink(self) -> None:
        try:
            self.chainlink_round = await self.chainlink.latest_round()
            self.chainlink_error = None
        except Exception as e:
            self.chainlink_error = repr(e)
        self.repaint()

    def repaint(self) -> None:
        live = self.query_one("#live-pane", LivePane)
        live.render_view(
            self.spot_price,
            self.prev_spot_price,
            self.last_update,
            self.poll_count,
            self.chainlink_round,
            self.chainlink_error,
            self.tick_error,
        )
        fifteen = self.query_one("#fifteen-pane", FifteenPane)
        fifteen.render_view(
            self.spot_price,
            self.recent_ticks,
            self.candles,
            self.minute_candles,
            self.store.predictions_by_period(),
            self.store.hit_rate(),
            self.candle_error or self.minute_error or self.tick_error,
        )

    async def on_unmount(self) -> None:
        await self.client.aclose()
        await self.chainlink.aclose()


def main() -> None:
    BTCTrackerApp().run()


if __name__ == "__main__":
    main()
