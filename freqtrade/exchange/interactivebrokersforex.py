"""Native Interactive Brokers forex exchange adapter for the Freqtrade stock/forex fork.

This module intentionally bypasses CCXT.  It translates between the
Freqtrade/CCXT-shaped interface used by the fork and IBKR's TWS API via
``ib_async`` (IDEALPRO cash forex).

Requirements (December 2026):
    * ``ib_async >= 3.0`` (``pip install -U "ib_async>=3.0"``), Python 3.11+.
      IBKR requires TWS / IB Gateway 10.51 or later for API connections from
      December 2026.  ``ib_insync`` and ``ib_async`` 2.x speak the old text
      protocol (API server version <= 178) and can no longer connect.
    * In TWS/Gateway: *Configure -> API -> Settings*: enable socket clients,
      untick **Read-Only API**, tick **Download open orders on connection**.

Supported trading model:
    * Forex (CASH / IDEALPRO) only
    * spot / long-only (no crypto-style margin modes)
    * market and limit orders
    * DAY / GTC / IOC / FOK time-in-force

Important design rules:
    * Freqtrade ``dry_run`` maps to IBKR **paper** trading (IB Gateway paper
      port, typically 4002). Orders are submitted through the TWS API and
      filled by IB's paper system — they are not simulated locally.
    * **Threading**: ib_async runs on a single asyncio event loop which must
      only be driven by one thread.  This adapter owns a private loop in a
      dedicated daemon thread (``ibkr-event-loop``); every request is
      marshalled onto it with ``run_coroutine_threadsafe``.  Freqtrade's main
      thread, the REST API thread and the reconnect supervisor can therefore
      all call into the adapter safely.  Never call blocking ``IB`` methods
      (``ib.reqXxx()``, ``ib.sleep()``) directly from other threads.
    * Historical data is requested in IBKR-sized chunks, walking backwards
      from the end of the requested window, with request pacing.
    * Currency balances come from the connected paper or live account
      (``CashBalance`` per currency — FX positions are *not* added on top,
      they are already reflected in the cash balances).
    * Missing forex candles are NOT fabricated across the weekend gap.
    * Order lifecycle always returns Freqtrade-normalized dicts; it does not
      raise for ordinary cancels/rejects.
"""

from __future__ import annotations

import asyncio
import atexit
import logging
import math
import threading
import time
from collections import deque
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from datetime import time as dtime
from decimal import Decimal
from itertools import pairwise
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd


try:
    import ib_async
    from ib_async import IB, Forex, LimitOrder, MarketOrder, Order, Trade
except ImportError as exc:  # pragma: no cover - environment problem
    raise ImportError(
        "The IBKR forex exchange needs ib_async>=3.0 (the maintained successor of "
        'ib_insync): pip install -U "ib_async>=3.0"'
    ) from exc

from freqtrade.enums import CandleType, MarginMode
from freqtrade.exceptions import (
    ConfigurationError,
    ExchangeError,
    InsufficientFundsError,
    InvalidOrderException,
    OperationalException,
    PricingError,
    TemporaryError,
)
from freqtrade.exchange.foreignexchange import Foreignexchange


try:  # ccxt rounding-mode constants (Freqtrade passes these to price_to_precision)
    from ccxt import ROUND, ROUND_DOWN, ROUND_UP, TRUNCATE
except ImportError:  # pragma: no cover
    TRUNCATE, ROUND, ROUND_UP, ROUND_DOWN = 0, 1, 2, 3

logger = logging.getLogger(__name__)

_IB_ASYNC_VERSION = str(getattr(ib_async, "__version__", "0"))
if _IB_ASYNC_VERSION.split(".")[0].isdigit() and int(_IB_ASYNC_VERSION.split(".")[0]) < 3:
    logger.warning(
        "ib_async %s only speaks API server versions <= 178 and cannot connect to "
        "TWS/Gateway 10.51+ (required by IBKR from December 2026). Upgrade: "
        'pip install -U "ib_async>=3.0"',
        _IB_ASYNC_VERSION,
    )

# ib_async 3.x types order quantities/prices as Decimal, 2.x as float.
_ORDER_USES_DECIMAL = isinstance(MarketOrder("BUY", 1).totalQuantity, Decimal)


def _wire_qty(value: float) -> Any:
    """Order quantity in the numeric type the installed ib_async expects."""
    whole = round(float(value))
    return Decimal(whole) if _ORDER_USES_DECIMAL else float(whole)


def _wire_price(value: float) -> Any:
    """Limit price in the numeric type the installed ib_async expects.

    Decimals are built from ``repr(float)`` and formatted positionally so the
    wire format never contains exponent notation (``1E-7``).
    """
    if not _ORDER_USES_DECIMAL:
        return float(value)
    return Decimal(format(Decimal(repr(float(value))), "f"))


# ---------------------------------------------------------------------------
# Global request throttle (IBKR pacing for non-historical requests)
# ---------------------------------------------------------------------------

_min_interval = 0.1
_last_request_ts = 0.0
_request_lock = threading.Lock()


def throttle() -> None:
    """Serialize IB API calls slightly to reduce pacing violations."""
    global _last_request_ts
    with _request_lock:
        now = time.time()
        elapsed = now - _last_request_ts
        if elapsed < _min_interval:
            time.sleep(_min_interval - elapsed)
        _last_request_ts = time.time()


class _HistoricalPacer:
    """Keep historical-data requests inside IBKR's pacing limits.

    IBKR limits: at most 60 historical requests per 10 minutes, at most 6
    per 2 seconds for the same contract, and no identical request within
    15 seconds.  We stay well below those numbers.
    """

    def __init__(self, max_per_window: int = 50, window: float = 600.0, min_gap: float = 0.6):
        self._max = max_per_window
        self._window = window
        self._min_gap = min_gap
        self._stamps: deque[float] = deque()
        self._lock = threading.Lock()

    def wait(self, should_stop: Callable[[], bool]) -> None:
        with self._lock:
            now = time.monotonic()
            while self._stamps and now - self._stamps[0] > self._window:
                self._stamps.popleft()
            delay = 0.0
            if len(self._stamps) >= self._max:
                delay = self._window - (now - self._stamps[0]) + 0.5
                logger.info(
                    "IBKR historical pacing: waiting %.0fs (%d requests in the last %.0fs).",
                    delay,
                    len(self._stamps),
                    self._window,
                )
            if self._stamps:
                delay = max(delay, self._min_gap - (now - self._stamps[-1]))
            end = time.monotonic() + max(0.0, delay)
            while time.monotonic() < end and not should_stop():
                time.sleep(min(1.0, max(0.0, end - time.monotonic())))
            self._stamps.append(time.monotonic())


class _IBRunner:
    """Owns a private asyncio event loop in a daemon thread.

    ib_async's event loop may only be driven by one thread.  All IB traffic
    (connect, requests, order placement, cancellation) is executed on this
    loop; callers block on a ``concurrent.futures.Future``.  Read-only cache
    accessors such as ``ib.positions()`` / ``ib.openTrades()`` /
    ``ib.accountValues()`` just read dicts and may be used from any thread.
    """

    def __init__(self) -> None:
        self.loop = asyncio.new_event_loop()
        self._started = threading.Event()
        self.thread = threading.Thread(target=self._main, name="ibkr-event-loop", daemon=True)
        self.thread.start()
        if not self._started.wait(5.0):
            raise OperationalException("IBKR event-loop thread failed to start.")

    def _main(self) -> None:
        asyncio.set_event_loop(self.loop)
        self.loop.call_soon(self._started.set)
        self.loop.run_forever()

    def run(self, coro: Any, timeout: float) -> Any:
        """Run ``coro`` on the IB loop and wait for its result."""
        if threading.current_thread() is self.thread:
            coro.close()
            raise RuntimeError("Blocking IB call attempted from the IB event-loop thread.")
        future = asyncio.run_coroutine_threadsafe(coro, self.loop)
        try:
            return future.result(timeout)
        except TimeoutError as exc:
            future.cancel()
            raise TimeoutError(f"IBKR request timed out after {timeout:.0f}s") from exc

    def call(self, func: Callable[..., Any], *args: Any, timeout: float = 10.0) -> Any:
        """Run a plain (non-async) function on the IB loop thread."""

        async def _invoke() -> Any:
            return func(*args)

        return self.run(_invoke(), timeout)

    def stop(self) -> None:
        if self.loop.is_running():
            self.loop.call_soon_threadsafe(self.loop.stop)


# IDEALPRO minimum order sizes (base-currency units).  Orders below these
# sizes are odd lots and receive inferior spreads.  Values follow IBKR's
# published forex min/max chart (approximate; account-specific limits may
# differ).
_IDEALPRO_MIN_BASE: dict[str, float] = {
    "USD": 25_000.0,
    "EUR": 20_000.0,
    "GBP": 20_000.0,
    "AUD": 25_000.0,
    "NZD": 35_000.0,
    "CAD": 25_000.0,
    "CHF": 25_000.0,
    "JPY": 2_500_000.0,
    "CNH": 150_000.0,
    "HKD": 200_000.0,
    "MXN": 300_000.0,
    "SGD": 35_000.0,
    "NOK": 150_000.0,
    "SEK": 175_000.0,
    "DKK": 150_000.0,
    "ZAR": 350_000.0,
    "TRY": 100_000.0,
}

# Fallback price increments when contract details are unavailable.  They are
# deliberately coarse (a multiple of the real minTick for the majors); the
# authoritative value comes from ``reqContractDetails().minTick``.
_DEFAULT_PRICE_TICK: dict[str, float] = {
    "JPY": 0.005,
    "DEFAULT": 0.00005,
}

# IBKR sends these as "errors" but they are status messages.
_IB_INFO_CODES = frozenset(
    {2103, 2104, 2105, 2106, 2107, 2108, 2119, 2137, 2158, 10167, 10168, 10285}
)
_HIST_FATAL_CODES = frozenset({321, 322, 10314, 200, 354, 10089, 10090})

try:
    _ET: Any = ZoneInfo("America/New_York")
except Exception:  # pragma: no cover - tzdata missing (e.g. bare Windows)
    _ET = None


class _OutdatedHistoryFilter(logging.Filter):
    """Drop Freqtrade's "Outdated history" warnings while forex is closed.

    Candles are legitimately stale over the weekend; the adapter announces the
    closed market (and the reopen time) itself.  Outside closed hours -- and
    after a short grace period for candles to refresh -- the warning is kept,
    because then it indicates a real data problem.
    """

    def __init__(self, exchange: Any) -> None:
        super().__init__()
        self._exchange = exchange

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            if "Outdated history" not in record.getMessage():
                return True
            return not self._exchange.market_is_quiet()
        except Exception:
            return True


class Interactivebrokersforex(Foreignexchange):
    """Freqtrade adapter for Interactive Brokers IDEALPRO forex."""

    RECONNECT_MAX_BACKOFF = 32.0
    RECONNECT_BASE_BACKOFF = 1.0

    # Freqtrade precision-mode constants.  Tick size is preferred because
    # IBKR expresses forex constraints as minTick increments.
    DECIMAL_PLACES = 2
    SIGNIFICANT_DIGITS = 3
    TICK_SIZE = 4

    _ft_has_default: dict[str, Any] = {
        "stoploss_on_exchange": False,
        "order_time_in_force": ["GTC", "DAY", "IOC", "FOK"],
        "ohlcv_candle_limit": 1000,
        "ohlcv_has_history": True,
        "ohlcv_partial_candle": True,
        "ohlcv_require_since": False,
        "ohlcv_volume_currency": "base",
        "tickers_have_quoteVolume": False,
        "tickers_have_percentage": False,
        "tickers_have_bid_ask": True,
        "tickers_have_price": True,
        "trades_limit": 1000,
        "trades_pagination": "time",
        "trades_pagination_arg": "since",
        "trades_has_history": False,
        "market_has_ticker": True,
        "market_has_ohlcv": True,
        "order_has_status": True,
        "order_has_type": True,
        "order_has_side": True,
        "order_has_time_in_force": True,
        "order_has_price": True,
        "order_has_amount": True,
        "order_has_cost": True,
        "order_has_fee": False,
        "order_has_slippage": False,
        "order_has_filled": True,
        "order_has_remaining": True,
        "order_statuses": {
            "apipending": "open",
            "pendingsubmit": "open",
            "presubmitted": "open",
            "submitted": "open",
            "pendingcancel": "open",
            "filled": "closed",
            "cancelled": "canceled",
            "canceled": "canceled",
            "apicancelled": "canceled",
            "inactive": "rejected",
            "rejected": "rejected",
        },
        "ws_enabled": True,
        "ws_auto_reconnect": True,
        "ws_reconnect_interval": 30,
        "balance_includes_unrealized_pnl": False,
        "contract_size": 1.0,
        "needs_trading_fees": False,
    }

    _METHOD_MAP = {
        "fetchTicker": "fetch_ticker",
        "fetchTickers": "fetch_tickers",
        "fetchOHLCV": "fetch_ohlcv",
        "fetchTrades": "fetch_trades",
        "fetchOpenOrders": "fetch_open_orders",
        "fetchOrders": "fetch_orders",
        "fetchOrder": "fetch_order",
        "fetchBalance": "fetch_balance",
        "fetchPositions": "fetch_positions",
        "createOrder": "create_order",
        "createMarketOrder": "create_order",
        "createLimitOrder": "create_order",
        "cancelOrder": "cancel_order",
        "cancelOrderWithResult": "cancel_order_with_result",
    }

    # Freqtrade timeframe -> (IBKR barSizeSetting, minutes).
    _TF_MAP = {
        "1m": ("1 min", 1),
        "2m": ("2 mins", 2),
        "3m": ("3 mins", 3),
        "5m": ("5 mins", 5),
        "10m": ("10 mins", 10),
        "15m": ("15 mins", 15),
        "20m": ("20 mins", 20),
        "30m": ("30 mins", 30),
        "1h": ("1 hour", 60),
        "2h": ("2 hours", 120),
        "4h": ("4 hours", 240),
        "8h": ("8 hours", 480),
        "1d": ("1 day", 1440),
    }

    _TIF_MAP = {
        "day": "DAY",
        "gtc": "GTC",
        "ioc": "IOC",
        "fok": "FOK",
    }

    # Default ports.  Gateway: live 4001 / paper 4002.  TWS: live 7496 / paper 7497.
    _PORTS = {
        "gateway": {"live": 4001, "paper": 4002},
        "tws": {"live": 7496, "paper": 7497},
    }

    # Default major pairs when no custom list is supplied.
    _DEFAULT_PAIRS: list[tuple[str, str]] = [
        ("EUR", "USD"),
        ("GBP", "USD"),
        ("USD", "JPY"),
        ("AUD", "USD"),
        ("USD", "CAD"),
        ("USD", "CHF"),
        ("NZD", "USD"),
        ("EUR", "GBP"),
        ("EUR", "JPY"),
        ("GBP", "JPY"),
        ("EUR", "AUD"),
        ("USD", "CNH"),
        ("USD", "MXN"),
        ("EUR", "CAD"),
        ("AUD", "JPY"),
        ("GBP", "CAD"),
        ("AUD", "CAD"),
        ("EUR", "NZD"),
        ("GBP", "AUD"),
        ("USD", "TRY"),
    ]

    def __init__(
        self,
        config: dict,
        *,
        exchange_config: dict | None = None,
        validate: bool = True,
        load_leverage_tiers: bool = False,
    ) -> None:
        super().__init__(
            config,
            exchange_config=exchange_config,
            validate=validate,
            load_leverage_tiers=load_leverage_tiers,
        )

        self.config = config
        exchange_conf = (
            exchange_config if exchange_config is not None else config.get("exchange", {})
        )
        self.exchange_config = exchange_conf
        self.id = "interactivebrokers"
        self.dry_run = bool(config.get("dry_run", False))

        self._ft_has = dict(self._ft_has_default)
        self._markets: dict[str, dict[str, Any]] = {}
        self._klines: dict[tuple[str, str, CandleType], pd.DataFrame] = {}
        self._klines_lock = threading.RLock()
        self._closed_refresh_ts: dict[tuple[str, str, CandleType], float] = {}
        # Epoch-ms before which a pair/timeframe is not re-requested (see refresh_latest_ohlcv).
        self._refresh_due_ms: dict[tuple[str, str, CandleType], int] = {}

        # Rate cache: pair -> (bid, ask, last, monotonic_time).
        self._rate_cache: dict[str, tuple[float, float, float, float]] = {}
        self._rate_cache_ttl = float(exchange_conf.get("rate_cache_ttl", 2.0))
        self._rate_cache_lock = threading.RLock()

        # IDEALPRO full interbank size starts around 20k-25k base units.
        # Odd lots are accepted by IB but get wider spreads. Default False so
        # Freqtrade's min-stake logic matches real IDEALPRO requirements.
        self.allow_odd_lots = bool(exchange_conf.get("allow_odd_lots", False))
        self.odd_lot_min_base = float(exchange_conf.get("odd_lot_min_base", 1_000.0))
        self.enforce_market_hours = bool(exchange_conf.get("ib_enforce_market_hours", True))
        self.block_duplicate_orders = bool(exchange_conf.get("ib_block_duplicate_orders", True))

        # Legacy local dry-run orders (ids "dry_run_*") created by older
        # builds of this adapter.  New orders always go to the IB paper account.
        self._dry_orders: dict[str, dict[str, Any]] = {}
        self._dry_order_lock = threading.RLock()

        # Connection settings.  ``ib_app`` selects the default port family.
        app = str(exchange_conf.get("ib_app") or config.get("ib_app") or "gateway").lower()
        if app not in self._PORTS:
            raise ConfigurationError(f"ib_app must be 'gateway' or 'tws', got {app!r}")
        self.host = str(exchange_conf.get("ib_host") or config.get("ib_host") or "127.0.0.1")
        self.client_id = int(self._first_set(exchange_conf, config, "ib_client_id", default=1))
        self.account = str(exchange_conf.get("ib_account") or config.get("ib_account") or "")
        self.connect_timeout = float(exchange_conf.get("ib_connect_timeout", 10.0))
        self.market_data_type = int(exchange_conf.get("ib_market_data_type", 1))
        self.quote_timeout = float(exchange_conf.get("ib_quote_timeout", 6.0))
        self.hist_timeout = float(exchange_conf.get("ib_hist_timeout", 45.0))
        # FX has no volume.  IBKR reports -1 for MIDPOINT bars, which would be
        # stored as 0 and make every ``volume > 0`` entry guard (e.g. Freqtrade's
        # SampleStrategy) block all trades.  Real candles therefore get this
        # placeholder; candles Freqtrade fills in for gaps/weekends stay 0.
        self.synthetic_volume = float(exchange_conf.get("ib_synthetic_volume", 1.0))
        if self.dry_run:
            self.port = int(
                self._first_set(exchange_conf, config, "ib_paper_port", default=None)
                or self._PORTS[app]["paper"]
            )
        else:
            self.port = int(
                self._first_set(exchange_conf, config, "ib_live_port", default=None)
                or self._PORTS[app]["live"]
            )

        self._running = True
        self._ws_connected = False
        self.connected = False
        self.is_shutting_down = False
        self._stop_event = threading.Event()
        self._connection_thread: threading.Thread | None = None
        self._reconnect_lock = threading.Lock()
        self._market_open_cache: tuple[bool, float] | None = None

        # Contract caches.
        self._contracts: dict[str, Forex] = {}  # qualified contracts
        self._contract_lock = threading.RLock()
        self._contract_meta: dict[str, dict[str, float]] = {}  # min_tick etc.
        self._contract_meta_fail: dict[str, float] = {}
        self._contract_meta_lock = threading.RLock()
        self._head_ts: dict[
            str, tuple[int | None, float]
        ] = {}  # pair -> (earliest bar ms, retry-after)

        # Streaming quotes (one persistent market-data line per pair).
        self._stream_tickers: dict[str, Any] = {}
        self._stream_lock = threading.RLock()

        # Error log fed by ib.errorEvent (used to interpret empty replies).
        self._ib_errors: deque[tuple[float, int, int, str]] = deque(maxlen=500)
        self._err_lock = threading.Lock()
        self._warned_mkt_data = False

        self._hist_pacer = _HistoricalPacer()
        self._hist_lock = threading.RLock()
        self._last_history_sync = 0.0

        # Market-closed announcements + suppression of stale-candle warnings.
        self._market_was_open: bool | None = None
        self._last_closed_notice = 0.0
        self.reopen_grace_seconds = float(exchange_conf.get("ib_reopen_grace_seconds", 120.0))
        if exchange_conf.get("ib_suppress_closed_warnings", True):
            strategy_logger = logging.getLogger("freqtrade.strategy.interface")
            for old in [
                f for f in strategy_logger.filters if isinstance(f, _OutdatedHistoryFilter)
            ]:
                strategy_logger.removeFilter(old)
            strategy_logger.addFilter(_OutdatedHistoryFilter(self))

        # Event loop thread + IB instance (created *on* the loop thread).
        self._runner = _IBRunner()
        self.ib: IB = self._runner.call(self._make_ib)

        atexit.register(self.close)

        if "candle_type_def" not in self.config:
            self.config["candle_type_def"] = "spot"

        logger.info(
            "Initialized interactivebrokers (%s, host=%s, port=%s, clientId=%s, ib_async=%s)",
            "dry-run/paper" if self.dry_run else "live",
            self.host,
            self.port,
            self.client_id,
            _IB_ASYNC_VERSION,
        )

        # Markets are static metadata and do not require a live connection.
        self.reload_markets(force=True)
        self.announce_market_state()

        try:
            self._connect_to_ib()
        except Exception as exc:
            if validate and not self.dry_run:
                raise OperationalException(
                    f"Could not connect to IBKR at {self.host}:{self.port}: {exc}"
                ) from exc
            logger.warning("IBKR connection deferred (dry-run or validate=False): %s", exc)

        if validate:
            self.validate_config(config)

        if self._ft_has["ws_enabled"]:
            self._setup_connection_supervisor()

    # ------------------------------------------------------------------
    # IB object construction / events (runs on the IB loop thread)
    # ------------------------------------------------------------------

    def _make_ib(self) -> IB:
        ib = IB()
        ib.errorEvent += self._on_ib_error
        ib.disconnectedEvent += self._on_ib_disconnected
        return ib

    def _on_ib_error(self, reqId: int, errorCode: int, errorString: str, *_: Any) -> None:
        with self._err_lock:
            self._ib_errors.append((time.monotonic(), int(reqId), int(errorCode), str(errorString)))
        if errorCode in (354, 10089, 10090, 10168) and not self._warned_mkt_data:
            self._warned_mkt_data = True
            logger.warning(
                "IBKR market data problem (%s): %s — for paper accounts without live FX "
                "data subscriptions set exchange.ib_market_data_type to 3 (delayed).",
                errorCode,
                errorString,
            )

    def _on_ib_disconnected(self) -> None:
        logger.warning("IBKR connection lost.")
        self._ws_connected = False
        self.connected = False
        with self._stream_lock:
            self._stream_tickers.clear()  # subscriptions die with the socket

    def _errors_since(self, mark: float) -> list[tuple[float, int, int, str]]:
        with self._err_lock:
            return [e for e in self._ib_errors if e[0] >= mark and e[2] not in _IB_INFO_CODES]

    # ------------------------------------------------------------------
    # Identity / capability
    # ------------------------------------------------------------------

    @property
    def name(self) -> str:
        return "interactivebrokers"

    @property
    def markets(self) -> dict[str, dict[str, Any]]:
        return self._markets

    @markets.setter
    def markets(self, value: dict[str, dict[str, Any]]) -> None:
        self._markets = value

    @property
    def timeframes(self) -> list[str]:
        return list(self._TF_MAP)

    @property
    def margin_mode(self):
        return MarginMode.NONE

    @property
    def precisionMode(self) -> int:
        return self.TICK_SIZE

    @property
    def precision_mode_price(self) -> int:
        return self.TICK_SIZE

    def get_option(self, option: str, default: Any = None) -> Any:
        return self._ft_has.get(option, default)

    def exchange_has(self, method: str) -> bool:
        mapped = self._METHOD_MAP.get(method, method)
        return hasattr(self, mapped)

    # ------------------------------------------------------------------
    # Basic exchange / spot contract
    # ------------------------------------------------------------------

    def get_proxy_coin(self) -> str:
        return str(self.config.get("stake_currency", "USD")).upper()

    def get_pair_base_currency(self, pair: str) -> str:
        return self._split_pair(pair)[0]

    def get_pair_quote_currency(self, pair: str) -> str:
        return self._split_pair(pair)[1]

    def get_contract_size(self, pair: str) -> float:
        del pair
        return 1.0

    def get_liquidation_price(self, *args: Any, **kwargs: Any) -> None:
        del args, kwargs

    def _contracts_to_amount(self, pair: str, num_contracts: float) -> float:
        del pair
        return float(num_contracts)

    def _amount_to_contracts(self, pair: str, amount: float) -> float:
        del pair
        return float(amount)

    def amount_to_contract_precision(self, pair: str, amount: float) -> float:
        return self.amount_to_precision(pair, amount)

    def balance_includes_unrealized_pnl(self) -> bool:
        return False

    def market_is_tradable(self, market: dict[str, Any]) -> bool:
        return bool(market.get("spot") and market.get("tradable") and market.get("active"))

    def validate_trading_mode_and_margin_mode(
        self,
        trading_mode: Any,
        margin_mode: Any,
        allow_none_margin_mode: bool = False,
        **kwargs: Any,
    ) -> None:
        del allow_none_margin_mode, kwargs
        if trading_mode and str(getattr(trading_mode, "value", trading_mode)).lower() != "spot":
            raise OperationalException(
                "interactivebrokers forex adapter supports spot trading only."
            )
        margin_text = str(getattr(margin_mode, "value", margin_mode) or "").lower()
        if margin_text not in ("", "none"):
            raise OperationalException(
                "interactivebrokers forex adapter does not expose crypto margin modes."
            )

    def validate_required_startup_candles(self, startup_candle_count: int, timeframe: str) -> bool:
        return timeframe in self._TF_MAP and startup_candle_count >= 0

    # ------------------------------------------------------------------
    # Connection lifecycle
    # ------------------------------------------------------------------

    def _connect_to_ib(self) -> None:
        with self._reconnect_lock:
            if self.ib.isConnected():
                self._ws_connected = True
                self.connected = True
                return

            logger.info(
                "Connecting to IBKR host=%s port=%s clientId=%s (%s)",
                self.host,
                self.port,
                self.client_id,
                "paper/dry-run" if self.dry_run else "live",
            )
            try:
                throttle()
                self._runner.run(
                    self.ib.connectAsync(
                        self.host,
                        self.port,
                        clientId=self.client_id,
                        timeout=self.connect_timeout,
                        account=self.account,
                    ),
                    timeout=self.connect_timeout + 20.0,
                )
            except ConnectionRefusedError as exc:
                self._mark_disconnected()
                raise OperationalException(
                    f"Connection refused: is TWS/IB Gateway running on {self.host}:{self.port}?"
                ) from exc
            except Exception as exc:
                self._mark_disconnected()
                self._safe_disconnect()
                raise OperationalException(
                    f"IBKR connect failed: {exc!r}. Check that the API is enabled, clientId "
                    f"{self.client_id} is not already in use, and that TWS/Gateway is 10.51+ "
                    "(required by ib_async 3.x)."
                ) from exc

            if not self.ib.isConnected():
                self._mark_disconnected()
                raise OperationalException("IBKR connect returned without an active session.")

            self._ws_connected = True
            self.connected = True
            self._after_connect()
            logger.info("IBKR connection established.")

    def _mark_disconnected(self) -> None:
        self._ws_connected = False
        self.connected = False

    def _safe_disconnect(self) -> None:
        try:
            self._runner.call(self.ib.disconnect, timeout=5.0)
        except Exception as exc:
            logger.debug("IBKR disconnect during cleanup failed: %s", exc)

    def _after_connect(self) -> None:
        """Post-connect housekeeping (all calls are cheap and non-blocking)."""
        try:
            version = self.ib.client.serverVersion()
            logger.info("IBKR API server version %s.", version)
        except Exception as exc:
            logger.debug("Could not read IBKR server version: %s", exc)
        try:
            self._runner.call(self.ib.reqMarketDataType, self.market_data_type)
        except Exception as exc:
            logger.warning("reqMarketDataType(%s) failed: %s", self.market_data_type, exc)
        if not self.account:
            try:
                accounts = list(self.ib.managedAccounts())
            except Exception:
                accounts = []
            if accounts:
                self.account = accounts[0]
                if len(accounts) > 1:
                    logger.warning(
                        "Multiple IBKR accounts %s; using %s. Set exchange.ib_account to choose.",
                        accounts,
                        self.account,
                    )
        # ib_async has already synchronised open orders, completed orders,
        # executions, positions and account values as part of connect().

    def _sync_order_history(self, timeout: float = 10.0) -> None:
        """Refresh completed orders and executions (e.g. after a bot restart).

        Rate limited; runs on the IB loop so it cannot race the event loop.
        """
        now = time.monotonic()
        if now - self._last_history_sync < 30.0 or not self.ib.isConnected():
            return
        self._last_history_sync = now

        async def _sync() -> None:
            for label, factory in (
                ("reqCompletedOrders", lambda: self.ib.reqCompletedOrdersAsync(False)),
                ("reqExecutions", lambda: self.ib.reqExecutionsAsync()),
            ):
                try:
                    await asyncio.wait_for(factory(), timeout)
                except Exception as exc:
                    logger.warning("IBKR %s failed/timed out: %r", label, exc)

        try:
            self._runner.run(_sync(), timeout=2 * timeout + 5)
        except Exception as exc:
            logger.warning("IBKR order-history sync failed: %s", exc)

    def ensure_connected(self) -> None:
        if self.is_shutting_down:
            raise OperationalException("Shutdown in progress.")
        if self.ib.isConnected():
            return

        backoff = self.RECONNECT_BASE_BACKOFF
        for attempt in range(1, 5):
            if self.is_shutting_down:
                break
            logger.warning("IBKR disconnected — reconnecting (attempt %d)…", attempt)
            try:
                self._connect_to_ib()
                return
            except Exception as exc:
                logger.error("Reconnect attempt %d failed: %s", attempt, exc)
                if self._stop_event.wait(backoff):
                    break
                backoff = min(backoff * 2, self.RECONNECT_MAX_BACKOFF)
        raise TemporaryError("Unable to reconnect to IBKR after multiple attempts.")

    def _setup_connection_supervisor(self) -> None:
        """Background reconnect loop.  It never issues IB requests itself
        except ``connect``, which is marshalled onto the IB loop thread."""
        if self._connection_thread and self._connection_thread.is_alive():
            return

        def _loop() -> None:
            backoff = self.RECONNECT_BASE_BACKOFF
            while self._running and not self.is_shutting_down:
                if self._stop_event.wait(backoff if not self.ib.isConnected() else 5.0):
                    break
                self.announce_market_state()
                if self.ib.isConnected():
                    backoff = self.RECONNECT_BASE_BACKOFF
                    continue
                try:
                    self._connect_to_ib()
                    backoff = self.RECONNECT_BASE_BACKOFF
                except Exception as exc:
                    logger.warning("IBKR supervisor reconnect failed: %s", exc)
                    backoff = min(backoff * 2, self.RECONNECT_MAX_BACKOFF)

        self._connection_thread = threading.Thread(
            target=_loop, daemon=True, name="ibkr-connection-supervisor"
        )
        self._connection_thread.start()

    def ws_start(self) -> None:
        try:
            self.ensure_connected()
            self._setup_connection_supervisor()
        except Exception as exc:
            logger.error("ws_start failed: %s", exc)
            self._ws_connected = False

    def ws_stop(self) -> None:
        self._safe_disconnect()
        self._ws_connected = False

    def ws_connection_reset(self) -> None:
        self.ws_stop()
        try:
            self._connect_to_ib()
            self._setup_connection_supervisor()
        except Exception as exc:
            logger.error("ws_connection_reset failed: %s", exc)

    def ws_health_check(self) -> bool:
        """Cheap liveness probe — no IB round trip."""
        return bool(self.ib.isConnected())

    def close(self) -> None:
        if self.is_shutting_down:
            return
        self.is_shutting_down = True
        self._running = False
        self._stop_event.set()
        try:
            if self.ib.isConnected():
                self._runner.call(self.ib.disconnect, timeout=5.0)
        except Exception as exc:
            logger.debug("Error during IBKR disconnect: %s", exc)
        self._ws_connected = False
        self.connected = False
        self._runner.stop()

    # ------------------------------------------------------------------
    # Markets / asset metadata
    # ------------------------------------------------------------------

    def reload_markets(self, force: bool = True, *, load_leverage_tiers: bool = False) -> None:
        del load_leverage_tiers
        self.get_markets(reload=force)

    def get_markets(
        self,
        reload: bool = False,
        params: dict | None = None,
        tradable_only: bool = False,
        active_only: bool = False,
    ) -> dict[str, dict[str, Any]]:
        del params
        if not reload and self._markets:
            return self._filtered_markets(tradable_only, active_only)

        custom = self.exchange_config.get("pair_whitelist") or self.config.get("exchange", {}).get(
            "pair_whitelist"
        )
        pairs: list[tuple[str, str]] = []
        if custom:
            for item in custom:
                try:
                    pairs.append(self._split_pair(str(item)))
                except ConfigurationError:
                    continue
        if not pairs:
            pairs = list(self._DEFAULT_PAIRS)

        markets: dict[str, dict[str, Any]] = {}
        for base, quote in pairs:
            pair = f"{base}/{quote}"
            min_qty = self._idealpro_min_base(base)
            price_tick = self._default_price_tick(pair)
            markets[pair] = {
                "id": pair,
                "symbol": pair,
                "base": base,
                "quote": quote,
                "spot": True,
                "tradable": True,
                "margin": False,
                "active": True,
                "maker": 0.0,
                "taker": 0.0,
                "info": {"base": base, "quote": quote, "exchange": "IDEALPRO"},
                "precision": {
                    "amount": 1.0,
                    "price": price_tick,
                },
                "limits": {
                    "amount": {"min": min_qty, "max": None},
                    "price": {"min": price_tick, "max": None},
                    "cost": {"min": None, "max": None},
                },
                "future": False,
                "swap": False,
                "option": False,
                "linear": False,
                "inverse": False,
                "contractSize": 1.0,
                "market_type": "spot",
            }
        self._markets = markets
        return self._filtered_markets(tradable_only, active_only)

    def _filtered_markets(
        self, tradable_only: bool, active_only: bool
    ) -> dict[str, dict[str, Any]]:
        markets = self._markets
        if tradable_only:
            markets = {k: v for k, v in markets.items() if v.get("tradable")}
        if active_only:
            markets = {k: v for k, v in markets.items() if v.get("active")}
        return markets

    # ------------------------------------------------------------------
    # Contracts / precision / stake limits
    # ------------------------------------------------------------------

    def _make_contract(self, pair: str) -> Forex:
        base, quote = self._split_pair(pair)
        return Forex(symbol=base, currency=quote, exchange="IDEALPRO")

    def _qualified_contract(self, pair: str) -> Forex:
        """Return a cached, conId-qualified IDEALPRO contract for ``pair``."""
        pair = self._normalise_pair_string(pair)
        with self._contract_lock:
            cached = self._contracts.get(pair)
        if cached is not None:
            return cached

        self.ensure_connected()
        contract = self._make_contract(pair)
        try:
            throttle()
            self._runner.run(self.ib.qualifyContractsAsync(contract), timeout=15.0)
        except Exception as exc:
            raise TemporaryError(f"Contract qualification failed for {pair}: {exc}") from exc
        if not getattr(contract, "conId", 0):
            raise InvalidOrderException(f"IBKR has no IDEALPRO contract for {pair}.")
        with self._contract_lock:
            self._contracts[pair] = contract
        return contract

    def _get_contract_meta(self, pair: str) -> dict[str, float] | None:
        pair = self._normalise_pair_string(pair)
        with self._contract_meta_lock:
            cached = self._contract_meta.get(pair)
            if cached:
                return cached
            if self._contract_meta_fail.get(pair, 0.0) > time.monotonic():
                return None
        if not self.ib.isConnected():
            return None
        try:
            contract = self._qualified_contract(pair)
            throttle()
            details = self._runner.run(self.ib.reqContractDetailsAsync(contract), timeout=10.0)
            if not details:
                raise ExchangeError("no contract details")
            min_tick = self._as_float(getattr(details[0], "minTick", 0.0), 0.0)
            meta = {"min_tick": min_tick if min_tick > 0 else self._default_price_tick(pair)}
            with self._contract_meta_lock:
                self._contract_meta[pair] = meta
                if pair in self._markets and meta["min_tick"] > 0:
                    self._markets[pair]["precision"]["price"] = meta["min_tick"]
                    self._markets[pair]["limits"]["price"]["min"] = meta["min_tick"]
            return meta
        except Exception as exc:
            logger.debug("reqContractDetails failed for %s: %s", pair, exc)
            with self._contract_meta_lock:
                # Don't hammer IB (and block callers) on every price rounding.
                self._contract_meta_fail[pair] = time.monotonic() + 60.0
            return None

    def get_precision_price(self, pair: str) -> float:
        meta = self._get_contract_meta(pair)
        if meta and meta.get("min_tick", 0) > 0:
            return float(meta["min_tick"])
        return float(
            self.markets.get(pair, {})
            .get("precision", {})
            .get("price", self._default_price_tick(pair))
        )

    def get_precision_amount(self, pair: str) -> float:
        return float(self.markets.get(pair, {}).get("precision", {}).get("amount", 1.0))

    def amount_to_precision(self, pair: str, amount: float) -> float:
        increment = self.get_precision_amount(pair)
        if increment <= 0:
            return float(amount)
        return self._round_to_increment(float(amount), increment, ROUND_DOWN)

    def price_to_precision(
        self, pair: str, price: float, *, rounding_mode: int | None = None
    ) -> float:
        """Snap ``price`` to the contract's minTick.

        Default is round-to-nearest.  (The old implementation always rounded
        *down*, which moves sell limits towards the market and buy limits away
        from it.)  Freqtrade's explicit ROUND_UP / ROUND_DOWN / TRUNCATE modes
        are honoured.
        """
        increment = self.get_precision_price(pair)
        if increment <= 0:
            return float(price)
        return self._round_to_increment(float(price), increment, rounding_mode)

    def get_min_pair_stake_amount(
        self,
        pair: str,
        price: float | None = None,
        stoploss: float = 0.0,
        leverage: float = 1.0,
        *args: Any,
        **kwargs: Any,
    ) -> float:
        del stoploss, leverage, args, kwargs
        base, _quote = self._split_pair(pair)
        if self.allow_odd_lots:
            min_base = max(1.0, float(self.odd_lot_min_base))
        else:
            min_base = self._idealpro_min_base(base)
        p = float(price or self.get_rate(pair, side="entry", is_short=False, refresh=True))
        # Stake is in quote (typically USD). Convert min base units to quote notional.
        return float(min_base * p)

    def get_max_pair_stake_amount(
        self,
        pair: str,
        price: float | None = None,
        leverage: float = 1.0,
        *args: Any,
        **kwargs: Any,
    ) -> float:
        del pair, price, leverage, args, kwargs
        return float("inf")

    def get_max_leverage(self, pair: str, stake_amount: float | None = None) -> float:
        del pair, stake_amount
        return 1.0

    # ------------------------------------------------------------------
    # Balances / positions
    # ------------------------------------------------------------------

    def get_balances(self) -> dict[str, dict[str, float]]:
        """Return spot balances per currency from the connected IB account.

        IBKR books a cash-forex trade straight into the per-currency cash
        balances (buying EUR.USD raises ``CashBalance[EUR]`` and lowers
        ``CashBalance[USD]``).  Those balances are the source of truth, so
        ``positions()`` must NOT be added on top — the old implementation did
        and double-counted every non-base currency.

        ``used`` is the amount reserved by open limit orders.
        """
        self.ensure_connected()
        balances = self._cash_balances()
        self._reserve_for_open_orders(balances)
        return balances

    def _cash_balances(self) -> dict[str, dict[str, float]]:
        """Per-currency ``CashBalance`` values (falls back to account summary)."""
        balances: dict[str, dict[str, float]] = {}
        try:
            values = (
                self.ib.accountValues(self.account) if self.account else self.ib.accountValues()
            )
        except Exception as exc:
            raise TemporaryError(f"accountValues failed: {exc}") from exc

        for item in values:
            if getattr(item, "tag", "") != "CashBalance":
                continue
            currency = str(getattr(item, "currency", "") or "").upper()
            if not currency or currency == "BASE":
                continue
            amount = self._as_float(getattr(item, "value", 0.0), 0.0)
            balances[currency] = {"free": amount, "used": 0.0, "total": amount}

        if balances:
            return balances

        # Account values not streamed yet - fall back to a one-off summary.
        try:
            summary = self._runner.run(self.ib.accountSummaryAsync(self.account), timeout=10.0)
        except Exception as exc:
            raise TemporaryError(f"accountSummary failed: {exc}") from exc
        for item in summary:
            currency = str(getattr(item, "currency", "") or "").upper()
            if getattr(item, "tag", "") == "TotalCashValue" and currency and currency != "BASE":
                amount = self._as_float(item.value, 0.0)
                balances[currency] = {"free": amount, "used": 0.0, "total": amount}
        return balances

    def _reserve_for_open_orders(self, balances: dict[str, dict[str, float]]) -> None:
        """Move funds tied up in resting limit orders from ``free`` to ``used``."""
        for trade in list(self.ib.openTrades()):
            pair = self._trade_pair(trade)
            if not pair:
                continue
            base, quote = pair.split("/", 1)
            order = trade.order
            remaining = max(
                0.0,
                self._as_float(getattr(order, "totalQuantity", 0.0))
                - self._as_float(getattr(trade.orderStatus, "filled", 0.0)),
            )
            if str(getattr(order, "action", "")).upper() == "BUY":
                currency = quote
                reserved = remaining * self._as_float(getattr(order, "lmtPrice", 0.0))
            else:
                currency, reserved = base, remaining
            if reserved > 0 and currency in balances:
                entry = balances[currency]
                entry["used"] += reserved
                entry["free"] = entry["total"] - entry["used"]

    def fetch_balance(self, params: dict | None = None) -> dict[str, dict[str, float]]:
        del params
        return self.get_balances()

    def fetch_positions(
        self, symbols: list[str] | None = None, params: dict | None = None
    ) -> list[dict[str, Any]]:
        del params
        self.ensure_connected()
        try:
            positions = list(self.ib.positions())
        except Exception as exc:
            raise TemporaryError(f"positions() failed: {exc}") from exc

        allowed = None
        if symbols:
            allowed = {self._normalise_pair_string(s) for s in symbols}

        result: list[dict[str, Any]] = []
        for pos in positions:
            base = str(getattr(pos.contract, "symbol", "") or "").upper()
            quote = str(getattr(pos.contract, "currency", "") or "").upper()
            if not base or not quote:
                continue
            if getattr(pos.contract, "secType", "CASH") != "CASH":
                continue
            pair = f"{base}/{quote}"
            if allowed is not None and pair not in allowed:
                continue
            qty = self._as_float(getattr(pos, "position", 0.0), 0.0)
            if abs(qty) < 1e-12:
                continue
            side = "short" if qty < 0 else "long"
            quantity = abs(qty)
            avg_cost = self._as_float(getattr(pos, "avgCost", 0.0), 0.0)
            result.append(
                {
                    "symbol": pair,
                    "amount": quantity,
                    "contracts": quantity,
                    "contractSize": 1.0,
                    "side": side,
                    "collateral": quantity * avg_cost if avg_cost else 0.0,
                    "initialMargin": 0.0,
                    "leverage": 1.0,
                    "unrealizedPnl": 0.0,
                    "currentPrice": 0.0,
                    "avgEntryPrice": avg_cost,
                    "info": {
                        "account": getattr(pos, "account", None),
                        "position": qty,
                        "avgCost": avg_cost,
                    },
                }
            )
        return result

    # ------------------------------------------------------------------
    # Pricing / ticker (persistent streaming market-data lines)
    # ------------------------------------------------------------------

    @staticmethod
    def _price_ok(value: Any) -> bool:
        try:
            number = float(value)
        except (TypeError, ValueError):
            return False
        return math.isfinite(number) and number > 0

    def _stream_ticker(self, pair: str) -> Any:
        """Return the live Ticker for ``pair``, subscribing on first use.

        One streaming line per pair replaces the old per-call snapshot: it is
        cheaper, not subject to snapshot pacing, and always current.  Lines
        are dropped on disconnect and re-created lazily.
        """
        with self._stream_lock:
            ticker = self._stream_tickers.get(pair)
            if ticker is not None:
                return ticker
            contract = self._qualified_contract(pair)
            throttle()
            try:
                ticker = self._runner.call(self.ib.reqMktData, contract, "", False, False)
            except Exception as exc:
                raise TemporaryError(f"reqMktData {pair}: {exc}") from exc
            self._stream_tickers[pair] = ticker
            return ticker

    def _drop_stream(self, pair: str) -> None:
        with self._stream_lock:
            ticker = self._stream_tickers.pop(pair, None)
        if ticker is not None:
            try:
                self._runner.call(self.ib.cancelMktData, ticker.contract)
            except Exception as exc:
                logger.debug("cancelMktData %s failed: %s", pair, exc)

    def _quote_ready(self, ticker: Any) -> bool:
        bid, ask = getattr(ticker, "bid", None), getattr(ticker, "ask", None)
        return (
            self._price_ok(bid)
            and self._price_ok(ask)
            and self._as_float(ask) >= self._as_float(bid)
        )

    @staticmethod
    def _ticker_dict(pair: str, ticker: Any) -> dict[str, Any]:
        as_float = Interactivebrokersforex._as_float
        bid_f, ask_f = as_float(ticker.bid), as_float(ticker.ask)
        last_raw = getattr(ticker, "last", None)
        last = (
            as_float(last_raw)
            if Interactivebrokersforex._price_ok(last_raw)
            else (bid_f + ask_f) / 2
        )
        mid = (bid_f + ask_f) / 2.0
        ts_ms = int(time.time() * 1000)
        return {
            "symbol": pair,
            "timestamp": ts_ms,
            "datetime": datetime.fromtimestamp(ts_ms / 1000, UTC).isoformat(),
            "last": mid,  # FX has no tape; mid is the fair "last"
            "close": mid,
            "bid": bid_f,
            "ask": ask_f,
            "bidVolume": None,
            "askVolume": None,
            "open": None,
            "high": None,
            "low": None,
            "baseVolume": None,
            "quoteVolume": None,
            "percentage": None,
            "info": {"ib_last": last},
        }

    def fetch_ticker(self, pair: str, params: dict | None = None) -> dict[str, Any]:
        del params
        pair = self._normalise_pair_string(pair)
        self.ensure_connected()
        ticker = self._stream_ticker(pair)
        deadline = time.monotonic() + self.quote_timeout
        while not self._quote_ready(ticker):
            if time.monotonic() > deadline:
                # Re-subscribe next time: the line may be stale or rejected.
                self._drop_stream(pair)
                raise PricingError(f"Timeout waiting for live quote on {pair}.")
            time.sleep(0.05)
        return self._ticker_dict(pair, ticker)

    def fetch_tickers(
        self, symbols: list[str] | None = None, params: dict | None = None
    ) -> dict[str, dict[str, Any]]:
        """Quotes for many pairs; subscribes to all first, then waits once."""
        del params
        pairs = [self._normalise_pair_string(p) for p in (symbols or list(self._markets))]
        self.ensure_connected()
        tickers: dict[str, Any] = {}
        for pair in pairs:
            try:
                tickers[pair] = self._stream_ticker(pair)
            except Exception as exc:
                logger.debug("No streaming line for %s: %s", pair, exc)
        deadline = time.monotonic() + self.quote_timeout
        while time.monotonic() < deadline and not all(
            self._quote_ready(t) for t in tickers.values()
        ):
            time.sleep(0.05)
        return {p: self._ticker_dict(p, t) for p, t in tickers.items() if self._quote_ready(t)}

    def _quote(self, pair: str, refresh: bool) -> tuple[float, float, float]:
        """(bid, ask, last) with a short TTL cache and historical fallback."""
        now = time.monotonic()
        if not refresh:
            with self._rate_cache_lock:
                cached = self._rate_cache.get(pair)
            if cached and now - cached[3] <= self._rate_cache_ttl:
                return cached[0], cached[1], cached[2]
        try:
            ticker = self.fetch_ticker(pair)
            bid = float(ticker.get("bid") or 0.0)
            ask = float(ticker.get("ask") or 0.0)
            last = float(ticker.get("last") or 0.0)
        except Exception as exc:
            logger.warning("Live rate failed for %s (%s); trying historical close.", pair, exc)
            last = self._fallback_historical_rate(pair)
            bid = ask = last
        with self._rate_cache_lock:
            self._rate_cache[pair] = (bid, ask, last, now)
        return bid, ask, last

    def get_rate(
        self,
        pair: str,
        side: str | None = None,
        is_short: bool = False,
        refresh: bool = True,
        *args: Any,
        **kwargs: Any,
    ) -> float:
        del args, kwargs
        pair = self._normalise_pair_string(pair)
        bid, ask, last = self._quote(pair, refresh)
        if side == "entry":
            rate = (bid if is_short else ask) or last
        elif side == "exit":
            rate = (ask if is_short else bid) or last
        else:
            rate = last or ((bid + ask) / 2.0 if bid and ask else 0.0)
        if rate <= 0:
            raise PricingError(f"Could not determine a usable rate for {pair}.")
        return rate

    def get_rates(self, pair: str, refresh: bool, is_short: bool) -> tuple[float, float]:
        pair = self._normalise_pair_string(pair)
        bid, ask, last = self._quote(pair, refresh)
        if bid <= 0 and ask <= 0 and last <= 0:
            raise PricingError(f"Could not determine rates for {pair}.")
        entry = (bid if is_short else ask) or last
        exit_rate = (ask if is_short else bid) or last
        return entry, exit_rate

    def get_conversion_rate(self, base: str, quote: str) -> float:
        base = base.upper()
        quote = quote.upper()
        if base == quote:
            return 1.0
        for pair, invert in ((f"{base}/{quote}", False), (f"{quote}/{base}", True)):
            try:
                ticker = self.fetch_ticker(pair)
            except Exception as exc:
                logger.debug("Conversion fetch failed for %s: %s", pair, exc)
                continue
            mid = float(ticker.get("last") or 0.0)
            if mid > 0:
                return 1.0 / mid if invert else mid
        raise PricingError(f"Cannot convert {base} to {quote}.")

    def _fallback_historical_rate(self, pair: str) -> float:
        timeframe = str(self.config.get("timeframe", "5m"))
        if timeframe not in self._TF_MAP:
            timeframe = "5m"
        df = self.get_historic_ohlcv(pair, timeframe=timeframe, limit=1)
        if df.empty:
            raise PricingError(f"No historical data available for {pair}.")
        close_price = float(df.iloc[-1]["close"])
        if close_price <= 0 or math.isnan(close_price):
            raise PricingError(f"Invalid historical close for {pair}.")
        return close_price

    # ------------------------------------------------------------------
    # Orders
    # ------------------------------------------------------------------

    _TERMINAL_STATUSES = frozenset({"Filled", "Cancelled", "Canceled", "ApiCancelled", "Inactive"})

    def create_order(  # noqa: C901
        self,
        pair: str,
        ordertype: str,
        side: str,
        amount: float,
        rate: float | None = None,
        leverage: float = 1.0,
        reduceOnly: bool = False,
        time_in_force: str = "GTC",
        params: dict | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        del leverage, reduceOnly
        params = params or {}
        pair = self._normalise_pair_string(pair)
        side_text = side.lower()
        if side_text not in {"buy", "sell"}:
            raise InvalidOrderException(f"Unsupported forex order side: {side}")
        if amount <= 0:
            raise InvalidOrderException(f"Order amount must be positive: {amount}")

        # Accept Freqtrade's rate= keyword as limit price.
        if rate is None:
            rate = kwargs.get("price") or params.get("price")

        tif = self._parse_tif(
            kwargs.get("time_in_force")
            or params.get("timeInForce")
            or params.get("time_in_force")
            or time_in_force
        )
        normalized_type = ordertype.lower()
        if normalized_type not in {"market", "limit"}:
            raise InvalidOrderException(
                f"Unsupported IBKR forex order type: {ordertype}. Supported: market, limit."
            )
        if normalized_type == "market" and tif == "GTC":
            # Freqtrade defaults to GTC.  A GTC *market* order is not a valid
            # combination on IDEALPRO, so use DAY (IOC/FOK are kept as given).
            tif = "DAY"

        qty = self.amount_to_precision(pair, amount)
        if qty <= 0:
            raise InvalidOrderException(f"Order quantity rounds to zero for {pair}.")
        base, _quote = self._split_pair(pair)
        min_qty = self._idealpro_min_base(base)
        if qty + 1e-9 < min_qty:
            logger.warning(
                "Order qty %s for %s is below IDEALPRO minimum %s (odd lot).",
                qty,
                pair,
                min_qty,
            )

        # NOTE: is_market_open() returns a (bool, seconds) tuple, which is
        # always truthy — unpack it.
        if self.enforce_market_hours:
            is_open, seconds_to_open = self.is_market_open()
            if not is_open:
                raise OperationalException(
                    f"Forex market is closed (opens in {seconds_to_open / 3600:.1f}h). "
                    "Order rejected."
                )

        self.ensure_connected()

        # Soft duplicate guard: refuse a second open order on same side/pair.
        if self.block_duplicate_orders:
            try:
                dups = [
                    o
                    for o in self.fetch_open_orders(pair)
                    if str(o.get("side", "")).lower() == side_text and o.get("status") == "open"
                ]
            except Exception:
                logger.exception("Error checking existing orders for %s", pair)
                dups = []
            if dups:
                raise InvalidOrderException(
                    f"Duplicate in-flight {side_text} order for {pair} ({len(dups)} open)."
                )

        contract = self._qualified_contract(pair)

        action = side_text.upper()
        if normalized_type == "market":
            order: Order = MarketOrder(action, _wire_qty(qty))
        else:
            if rate is None or float(rate) <= 0:
                raise PricingError(f"A limit order for {pair} requires a positive rate.")
            limit_price = self.price_to_precision(pair, float(rate))
            if limit_price <= 0:
                raise InvalidOrderException(f"Invalid limit price {rate} for {pair}")
            order = LimitOrder(action, _wire_qty(qty), _wire_price(limit_price))
        order.tif = tif
        if self.account:
            order.account = self.account

        client_order_id = params.get("client_order_id") or kwargs.get("client_order_id")
        if client_order_id:
            order.orderRef = str(client_order_id)

        try:
            throttle()
            # placeOrder writes to the socket: it must run on the loop thread.
            trade = self._runner.call(self.ib.placeOrder, contract, order, timeout=15.0)
        except Exception as exc:
            raise self._translate_ib_error(exc, f"create {side_text} {pair}") from exc

        # Wait briefly for acknowledgement / fill (market) / resting (limit).
        deadline = time.monotonic() + 12.0
        while time.monotonic() < deadline and not self.is_shutting_down:
            status = str(getattr(trade.orderStatus, "status", "") or "")
            if status in self._TERMINAL_STATUSES:
                break
            if status in {"Submitted", "PreSubmitted"} and normalized_type == "limit":
                break  # a resting limit order is enough
            time.sleep(0.1)

        # Transient 10349: TWS may flip Cancelled -> PreSubmitted.
        self._wait_for_10349_recovery(trade, pair, qty)

        status = str(getattr(trade.orderStatus, "status", "") or "")
        filled = self._as_float(getattr(trade.orderStatus, "filled", 0.0), 0.0)
        if status in {"Cancelled", "Canceled", "ApiCancelled", "Inactive"} and filled <= 0:
            code, message = self._trade_error(trade)
            lowered = message.lower()
            if any(t in lowered for t in ("insufficient", "available funds", "margin")):
                raise InsufficientFundsError(f"IBKR rejected {side_text} {pair}: {message}")
            logger.warning(
                "IBKR order %s for %s ended as %s (%s): %s",
                getattr(trade.order, "orderId", "?"),
                pair,
                status,
                code,
                message,
            )

        return self._normalize_trade(trade, pair, requested_rate=rate)

    def _find_trade(self, oid: int) -> Trade | None:
        trades = list(self.ib.trades())
        for trade in trades:
            if int(getattr(trade.order, "orderId", 0) or 0) == oid:
                return trade
        for trade in trades:  # permId is stable across sessions
            if oid > 0 and int(getattr(trade.order, "permId", 0) or 0) == oid:
                return trade
        return None

    def _order_from_fills(self, oid: int, pair: str) -> dict[str, Any] | None:
        """Rebuild a closed order from executions (orders from before a restart)."""
        fills = [
            f for f in self.ib.fills() if int(getattr(f.execution, "orderId", -1) or -1) == oid
        ]
        if not fills:
            return None
        qty = sum(self._as_float(f.execution.shares) for f in fills)
        if qty <= 0:
            return None
        notional = sum(
            self._as_float(f.execution.shares) * self._as_float(f.execution.price) for f in fills
        )
        avg = notional / qty
        side = "buy" if str(getattr(fills[0].execution, "side", "BOT")).upper() == "BOT" else "sell"
        contract = fills[0].contract
        symbol = pair or f"{str(contract.symbol).upper()}/{str(contract.currency).upper()}"
        last_ts = max(self._datetime_to_ms(f.execution.time) for f in fills)
        first_ts = min(self._datetime_to_ms(f.execution.time) for f in fills)
        return {
            "id": str(oid),
            "clientOrderId": getattr(fills[0].execution, "orderRef", None),
            "symbol": symbol,
            "type": "market",
            "side": side,
            "price": avg,
            "average": avg,
            "amount": qty,
            "filled": qty,
            "remaining": 0.0,
            "status": "closed",
            "timestamp": first_ts,
            "lastTradeTimestamp": last_ts,
            "datetime": datetime.fromtimestamp(first_ts / 1000, UTC).isoformat(),
            "cost": qty * avg,
            "fee": None,
            "timeInForce": None,
            "info": {"ib_status": "Filled", "source": "executions"},
        }

    def fetch_order(
        self, order_id: str, symbol: str | None = None, params: dict | None = None
    ) -> dict[str, Any]:
        del params
        if not order_id:
            raise InvalidOrderException("Order id is required.")

        pair = self._normalise_pair_string(symbol) if symbol else ""

        # Legacy local dry-run ids (from older adapter builds).
        if str(order_id).startswith("dry_run_"):
            return self._fetch_dry_order(str(order_id), pair)

        self.ensure_connected()
        try:
            oid = int(order_id)
        except (TypeError, ValueError) as exc:
            raise InvalidOrderException(f"Invalid IBKR order id: {order_id}") from exc

        trade = self._find_trade(oid)
        if trade is None:
            # Not in cache (e.g. bot restarted): pull completed orders + executions.
            self._sync_order_history()
            trade = self._find_trade(oid)
        if trade is not None:
            return self._normalize_trade(trade, pair or self._trade_pair(trade))

        rebuilt = self._order_from_fills(oid, pair)
        if rebuilt is not None:
            return rebuilt

        raise InvalidOrderException(f"IBKR order {order_id} was not found.")

    def check_order_canceled_empty(self, order: dict[str, Any]) -> bool:
        if not isinstance(order, dict):
            return False
        status = str(order.get("status") or "").lower()
        filled = float(order.get("filled") or 0.0)
        return status in {
            "canceled",
            "cancelled",
            "expired",
            "rejected",
            "inactive",
        } and math.isclose(filled, 0.0, abs_tol=1e-12)

    def cancel_order(  # noqa: C901
        self, order_id: str, pair: str = "", params: dict | None = None
    ) -> dict[str, Any]:
        del params
        if str(order_id).startswith("dry_run_"):
            with self._dry_order_lock:
                order = self._dry_orders.get(str(order_id))
                if not order:
                    raise InvalidOrderException(f"Dry-run order {order_id} not found.")
                if order["status"] == "open":
                    order["status"] = "canceled"
                    order["remaining"] = max(0.0, order["amount"] - order["filled"])
                return dict(order)

        self.ensure_connected()
        try:
            oid = int(order_id)
        except (TypeError, ValueError) as exc:
            raise InvalidOrderException(f"Invalid IBKR order id: {order_id}") from exc

        target: Trade | None = None
        for trade in self.ib.openTrades():
            if int(getattr(trade.order, "orderId", 0) or 0) == oid:
                target = trade
                break
        if target is None:
            target = self._find_trade(oid)

        if target is None:
            # Already gone — return its final state if we can find it.
            try:
                return self.fetch_order(order_id, pair)
            except InvalidOrderException:
                return {
                    "id": str(order_id),
                    "symbol": pair,
                    "type": "limit",
                    "side": "sell",
                    "amount": 0.0,
                    "filled": 0.0,
                    "remaining": 0.0,
                    "status": "canceled",
                    "price": None,
                    "average": None,
                    "cost": 0.0,
                    "fee": None,
                    "info": {},
                }

        if str(getattr(target.orderStatus, "status", "")) in self._TERMINAL_STATUSES:
            return self._normalize_trade(target, pair or self._trade_pair(target))

        try:
            throttle()
            # cancelOrder writes to the socket: run it on the loop thread.
            self._runner.call(self.ib.cancelOrder, target.order, timeout=10.0)
        except Exception as exc:
            if "filled" in str(exc).lower():
                return self._normalize_trade(target, pair or self._trade_pair(target))
            raise InvalidOrderException(f"Could not cancel IBKR order {order_id}: {exc}") from exc

        # Cancel is async — wait briefly for terminal state.
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            if str(getattr(target.orderStatus, "status", "") or "") in self._TERMINAL_STATUSES:
                break
            time.sleep(0.1)

        return self._normalize_trade(target, pair or self._trade_pair(target))

    def cancel_order_with_result(self, order_id: str, pair: str, amount: float) -> dict[str, Any]:
        try:
            return self.cancel_order(order_id, pair)
        except InvalidOrderException:
            try:
                return self.fetch_order(order_id, pair)
            except InvalidOrderException:
                return {
                    "id": order_id,
                    "symbol": pair,
                    "type": "limit",
                    "side": "sell",
                    "amount": amount,
                    "filled": 0.0,
                    "remaining": amount,
                    "status": "canceled",
                    "price": None,
                    "average": None,
                    "cost": 0.0,
                    "fee": None,
                    "info": {},
                }

    def fetch_open_orders(
        self,
        symbol: str | None = None,
        since: int | None = None,
        limit: int | None = None,
        params: dict | None = None,
    ) -> list[dict[str, Any]]:
        del params
        self.ensure_connected()
        wanted = self._normalise_pair_string(symbol) if symbol else None
        result: list[dict[str, Any]] = []
        for trade in list(self.ib.openTrades()):
            if not hasattr(trade, "contract") or not hasattr(trade, "order"):
                continue
            pair = self._trade_pair(trade)
            if wanted and pair != wanted:
                continue
            normalized = self._normalize_trade(trade, pair)
            if since is not None and (normalized.get("timestamp") or 0) < since:
                continue
            result.append(normalized)
        if limit:
            result = result[: int(limit)]
        return result

    def fetch_orders(
        self,
        pair: str,
        since: int | datetime | None = None,
        params: dict | None = None,
    ) -> list[dict[str, Any]]:
        del params
        pair = self._normalise_pair_string(pair)
        self.ensure_connected()
        since_ms = None
        if since is not None:
            since_ms = int(since.timestamp() * 1000) if isinstance(since, datetime) else int(since)
        result: list[dict[str, Any]] = []
        for trade in list(self.ib.trades()):
            if self._trade_pair(trade) != pair:
                continue
            normalized = self._normalize_trade(trade, pair)
            if since_ms is not None and (normalized.get("timestamp") or 0) < since_ms:
                continue
            result.append(normalized)
        return result

    # ------------------------------------------------------------------
    # Fees / fills
    # ------------------------------------------------------------------

    def get_fee(self, symbol: str, now: Any = None, taker_or_maker: str | None = None) -> float:
        del symbol, now, taker_or_maker
        # IBKR commissions are account/tier specific; do not invent a crypto rate.
        return 0.0

    def order_has_fee(self, order: dict[str, Any]) -> bool:
        del order
        return False

    def get_funding_fees(
        self,
        pair: str,
        amount: float,
        is_short: bool = False,
        open_date: datetime | None = None,
        **kwargs: Any,
    ) -> float:
        del pair, amount, is_short, open_date, kwargs
        return 0.0

    def get_order_id_conditional(self, order: dict[str, Any]) -> str:
        if not isinstance(order, dict):
            raise InvalidOrderException("Invalid order object: expected a dictionary.")
        order_id = order.get("id")
        if not order_id:
            raise InvalidOrderException("Order object does not contain an id.")
        return str(order_id)

    def get_trades_for_order(  # noqa: C901
        self,
        order_id: str,
        symbol: str,
        since: int | datetime | dict | None = None,
        params: dict | None = None,
        **kwargs: Any,
    ) -> list[dict[str, Any]]:
        del kwargs
        if isinstance(since, dict):
            params = params or since
            since = None
        del params
        symbol = self._normalise_pair_string(symbol)
        if not order_id:
            raise InvalidOrderException("Order id is required for fill lookup.")

        if str(order_id).startswith("dry_run_"):
            with self._dry_order_lock:
                order = self._dry_orders.get(str(order_id))
            if not order:
                return []
            filled = float(order.get("filled") or 0.0)
            if filled <= 0:
                return []
            average = float(order.get("average") or order.get("price") or 0.0)
            timestamp = int(
                order.get("lastTradeTimestamp") or order.get("timestamp") or time.time() * 1000
            )
            return [
                {
                    "id": f"{order_id}:fill",
                    "timestamp": timestamp,
                    "datetime": datetime.fromtimestamp(timestamp / 1000, UTC).isoformat(),
                    "symbol": symbol,
                    "side": str(order.get("side") or "buy").lower(),
                    "price": average,
                    "amount": filled,
                    "cost": filled * average,
                    "fee": None,
                    "fees": [],
                    "order": order_id,
                    "info": {"dry_run": True},
                }
            ]

        self.ensure_connected()
        try:
            oid = int(order_id)
        except (TypeError, ValueError):
            return []

        since_ms: int | None = None
        if since is not None:
            since_ms = int(since.timestamp() * 1000) if isinstance(since, datetime) else int(since)

        fills: list[dict[str, Any]] = []
        seen: set[str] = set()
        for fill in list(self.ib.fills()):
            execution = getattr(fill, "execution", None)
            if execution is None or int(getattr(execution, "orderId", -1) or -1) != oid:
                continue
            exec_id = str(getattr(execution, "execId", f"{order_id}:{len(fills)}"))
            if exec_id in seen:
                continue
            qty = self._as_float(getattr(execution, "shares", 0.0), 0.0)
            price = self._as_float(getattr(execution, "price", 0.0), 0.0)
            if qty <= 0 or price <= 0:
                continue
            timestamp = self._datetime_to_ms(getattr(execution, "time", None)) or int(
                time.time() * 1000
            )
            if since_ms is not None and timestamp < since_ms:
                continue
            seen.add(exec_id)
            fills.append(
                {
                    "id": exec_id,
                    "timestamp": timestamp,
                    "datetime": datetime.fromtimestamp(timestamp / 1000, UTC).isoformat(),
                    "symbol": symbol,
                    "side": "buy"
                    if str(getattr(execution, "side", "BOT")).upper() == "BOT"
                    else "sell",
                    "price": price,
                    "amount": qty,
                    "cost": qty * price,
                    "fee": None,
                    "fees": [],
                    "order": str(order_id),
                    "info": {},
                }
            )
        fills.sort(key=lambda item: (item["timestamp"], item["id"]))
        return fills

    def extract_cost_curr_rate(self, *args: Any, **kwargs: Any) -> tuple[float, str, float]:
        del args, kwargs
        return 0.0, "USD", 0.0

    def handle_order_fee(self, *args: Any, **kwargs: Any) -> None:
        del args, kwargs

    # ------------------------------------------------------------------
    # Historical OHLCV
    # ------------------------------------------------------------------

    def validate_timeframes(self, timeframes: str | list[str]) -> None:
        values = [timeframes] if isinstance(timeframes, str) else list(timeframes)
        unsupported = [tf for tf in values if tf not in self._TF_MAP]
        if unsupported:
            raise ConfigurationError(
                f"Unsupported IBKR forex timeframe(s): {', '.join(unsupported)}. "
                f"Supported: {', '.join(self._TF_MAP)}"
            )

    def ohlcv_candle_limit(
        self, timeframe: str, candle_type: str = "spot", since_ms: int | None = None
    ) -> int:
        del candle_type, since_ms
        self.validate_timeframes(timeframe)
        return int(self._ft_has.get("ohlcv_candle_limit", 1000))

    def get_historic_ohlcv(
        self,
        pair: str,
        timeframe: str | None = None,
        since: int | None = None,
        limit: int = 1000,
        params: dict | None = None,
        since_ms: int | None = None,
        is_new_pair: bool = False,
        candle_type: str = "spot",
        until_ms: int | None = None,
    ) -> pd.DataFrame:
        """Candles for ``[since_ms, until_ms]`` (all of them), or the last
        ``limit`` candles when no ``since`` is given.  The still-forming candle
        is dropped, like Freqtrade's CCXT path does."""
        del is_new_pair, candle_type, params
        # Accept both (pair, timeframe, ...) and legacy (pair, since, timeframe).
        if isinstance(timeframe, (int, float)) and since is None:
            since = int(timeframe)
            timeframe = None
        tf = timeframe or str(self.config.get("timeframe", "1h"))
        return self._fetch_bars_df(
            pair=pair,
            timeframe=tf,
            since_ms=since if since is not None else since_ms,
            limit=limit,
            until_ms=until_ms,
            drop_incomplete=True,
        )

    def fetch_ohlcv(
        self,
        symbol: str,
        timeframe: str = "1h",
        since: int | None = None,
        limit: int | None = None,
        params: dict | None = None,
    ) -> list[list[Any]]:
        del params
        df = self._fetch_bars_df(
            pair=symbol,
            timeframe=timeframe,
            since_ms=since,
            limit=limit or 500,
        )
        if df.empty:
            return []
        pair_text = self._normalise_pair_string(symbol)
        with self._klines_lock:
            self._klines[(pair_text, timeframe, CandleType.SPOT)] = df.copy()
        return [
            [
                self._datetime_to_ms(row.date),
                float(row.open),
                float(row.high),
                float(row.low),
                float(row.close),
                float(row.volume),
            ]
            for row in df.itertuples(index=False)
        ]

    def klines(
        self,
        pair: Any,
        timeframe: str | None = None,
        *,
        candle_type: CandleType | str = CandleType.SPOT,
        copy: bool = True,
        **kwargs: Any,
    ) -> pd.DataFrame:
        del kwargs
        pair_text = self._normalise_pair_string(pair)
        if isinstance(pair, tuple) and len(pair) >= 2 and timeframe is None:
            timeframe = str(pair[1])
        if timeframe is None:
            raise ConfigurationError("timeframe is required for klines()")

        if isinstance(pair, tuple) and len(pair) >= 3:
            candle_type = pair[2]
        if not isinstance(candle_type, CandleType):
            candle_type = CandleType.from_string(str(candle_type))

        key = (pair_text, timeframe, candle_type)
        with self._klines_lock:
            cached = self._klines.get(key)
            if cached is not None:
                return cached.copy() if copy else cached

        df = self.get_historic_ohlcv(
            pair_text, timeframe, limit=self._initial_candle_limit(timeframe)
        )
        if not df.empty:
            with self._klines_lock:
                self._klines[key] = df.copy()
        return df.copy() if copy else df

    def refresh_latest_ohlcv(  # noqa: C901
        self,
        pair_list: list[Any],
        *,
        since_ms: int | None = None,
        cache: bool = True,
        drop_incomplete: bool | None = None,
    ) -> dict[tuple[str, str, CandleType], pd.DataFrame]:
        # The market being closed must never block the bot (the old code slept
        # for up to ~2 days here, freezing RPC/API, stop and reload).  While
        # closed we only re-check every 10 minutes to pick up the final bars.
        is_open, _until_open = self.is_market_open()

        result: dict[tuple[str, str, CandleType], pd.DataFrame] = {}
        use_drop_incomplete = (
            self._ft_has.get("ohlcv_partial_candle", True)
            if drop_incomplete is None
            else bool(drop_incomplete)
        )

        for item in pair_list or []:
            if isinstance(item, tuple) and len(item) >= 3:
                pair_text = self._normalise_pair_string(item[0])
                timeframe = str(item[1])
                raw_candle_type = item[2]
            elif isinstance(item, tuple) and len(item) == 2:
                pair_text = self._normalise_pair_string(item[0])
                timeframe = str(item[1])
                raw_candle_type = CandleType.SPOT
            else:
                pair_text = self._normalise_pair_string(item)
                timeframe = str(self.config.get("timeframe", "1m"))
                raw_candle_type = CandleType.SPOT

            candle_type = (
                raw_candle_type
                if isinstance(raw_candle_type, CandleType)
                else CandleType.from_string(str(raw_candle_type))
            )
            key = (pair_text, timeframe, candle_type)

            try:
                fetch_since = since_ms
                with self._klines_lock:
                    existing = self._klines.get(key)
                    existing_last_ms = (
                        self._datetime_to_ms(existing["date"].iloc[-1])
                        if existing is not None and not existing.empty
                        else None
                    )
                have_data = existing is not None and not existing.empty

                if existing is not None and have_data and not is_open:
                    last_check = self._closed_refresh_ts.get(key, 0.0)
                    if time.monotonic() - last_check < 600.0:
                        result[key] = existing.copy()
                        continue
                    self._closed_refresh_ts[key] = time.monotonic()

                # Freqtrade calls this every few seconds; only hit IBKR when a
                # new candle is due (or a retry is due), otherwise the
                # historical pacing limit is exhausted within minutes.
                now_ms = int(time.time() * 1000)
                tf_ms = self._timeframe_seconds(timeframe) * 1000
                if since_ms is None and now_ms < self._refresh_due_ms.get(key, 0):
                    if existing is not None and have_data:
                        result[key] = existing.copy()
                    continue

                if fetch_since is None and existing_last_ms is not None:
                    fetch_since = max(
                        0, existing_last_ms - self._timeframe_seconds(timeframe) * 1000
                    )

                limit = self._initial_candle_limit(timeframe) if not have_data else 10
                df = self.get_historic_ohlcv(
                    pair_text,
                    timeframe,
                    since=fetch_since,
                    limit=limit,
                )
                if df.empty:
                    self._refresh_due_ms[key] = now_ms + 30_000
                    if existing is not None and have_data:
                        result[key] = existing.copy()
                    continue

                if existing is not None and have_data:
                    df = pd.concat([existing, df], ignore_index=True)
                    df = (
                        df.sort_values("date")
                        .drop_duplicates("date", keep="last")
                        .reset_index(drop=True)
                    )

                if use_drop_incomplete and not df.empty:
                    now = pd.Timestamp.now(tz="UTC")
                    tf_ms = self._timeframe_seconds(timeframe) * 1000
                    last_ms = self._datetime_to_ms(df["date"].iloc[-1])
                    current_bucket = (int(now.timestamp() * 1000) // tf_ms) * tf_ms
                    if last_ms >= current_bucket and len(df) > 1:
                        df = df.iloc[:-1].copy()

                if cache:
                    with self._klines_lock:
                        self._klines[key] = df.copy()
                result[key] = df.copy()

                # Next fetch: just after the next candle boundary.  If the
                # newest closed candle has not shown up yet (IBKR lags a few
                # seconds), retry soon instead of waiting a whole candle.
                self._refresh_due_ms[key] = (now_ms // tf_ms + 1) * tf_ms + 3_000
                if is_open and tf_ms < 86_400_000 and not df.empty:
                    expected_last = (now_ms // tf_ms - 1) * tf_ms
                    if self._datetime_to_ms(df["date"].iloc[-1]) < expected_last:
                        self._refresh_due_ms[key] = now_ms + 15_000
            except Exception as exc:
                self._refresh_due_ms[key] = int(time.time() * 1000) + 30_000
                logger.warning(
                    "Unable to refresh %s %s candles: %s",
                    key,
                    timeframe,
                    exc,
                )
        return result

    # -- chunked historical download ------------------------------------

    @staticmethod
    def _chunk_spec(tf_seconds: int) -> tuple[str, int]:
        """(IBKR durationStr, step seconds) per request for a bar size.

        These follow IBKR's valid duration / bar-size table (1 min bars: up to
        1 D, 3-20 min bars: up to 1 W, 30 min and up: up to 1 M, daily: 1 Y).
        The step never exceeds the real span of the duration (a calendar month
        can be 28 days) so consecutive chunks never leave gaps.
        """
        if tf_seconds <= 60:
            return "1 D", 86_400
        if tf_seconds <= 1_200:
            return "1 W", 7 * 86_400
        if tf_seconds < 86_400:
            return "1 M", 28 * 86_400
        return "1 Y", 360 * 86_400

    @staticmethod
    def _ib_end_str(end_ms: int) -> str:
        """endDateTime in IBKR's unambiguous UTC form ``yyyymmdd-hh:mm:ss``."""
        return datetime.fromtimestamp(end_ms / 1000, UTC).strftime("%Y%m%d-%H:%M:%S")

    def _head_timestamp_ms(self, pair: str, contract: Forex) -> int | None:
        """Earliest available MIDPOINT bar (ms), cached; ``None`` if unknown."""
        with self._contract_meta_lock:
            cached = self._head_ts.get(pair)
        if cached is not None and (cached[0] is not None or cached[1] > time.monotonic()):
            return cached[0]
        value: int | None = None
        try:
            self._hist_pacer.wait(lambda: self.is_shutting_down)
            head = self._runner.run(
                self.ib.reqHeadTimeStampAsync(contract, "MIDPOINT", False, 2), timeout=20.0
            )
            if head:
                ms = self._datetime_to_ms(head)
                value = ms if ms > 0 else None
        except Exception as exc:
            logger.debug("reqHeadTimeStamp failed for %s: %s", pair, exc)
        with self._contract_meta_lock:
            self._head_ts[pair] = (value, time.monotonic() + 600.0)
        if value:
            logger.debug(
                "IBKR %s MIDPOINT history starts %s", pair, self._ms_to_datetime(value).isoformat()
            )
        return value

    def _request_bars(
        self, pair: str, contract: Forex, end_arg: str, duration: str, bar_size: str
    ) -> list[Any]:
        """One paced ``reqHistoricalData`` with error interpretation + retry.

        ib_async returns ``[]`` both for "no data" and for failures, and only
        reports the reason through ``errorEvent``; we read that back so that a
        pacing violation, a rejected request or a silent timeout is not
        mistaken for an empty window.
        """
        context = f"{pair} end={end_arg or 'now'!r} duration={duration!r} bar={bar_size!r}"
        # Validated against _TF_MAP; ib_async types this as a Literal.
        bar_size_setting: Any = bar_size
        for attempt in range(1, 4):
            if self.is_shutting_down:
                return []
            self.ensure_connected()
            self._hist_pacer.wait(lambda: self.is_shutting_down)
            mark = time.monotonic()
            try:
                bars = self._runner.run(
                    self.ib.reqHistoricalDataAsync(
                        contract,
                        endDateTime=end_arg,
                        durationStr=duration,
                        barSizeSetting=bar_size_setting,
                        whatToShow="MIDPOINT",
                        useRTH=False,
                        formatDate=2,  # epoch seconds => unambiguous UTC
                        timeout=self.hist_timeout,
                    ),
                    timeout=self.hist_timeout + 15.0,
                )
            except TimeoutError:
                logger.warning("IBKR historical request timed out (%d/3): %s", attempt, context)
                continue
            except Exception as exc:
                raise self._translate_ib_error(exc, f"fetch bars {context}") from exc

            if bars:
                return list(bars)

            elapsed = time.monotonic() - mark
            errors = self._errors_since(mark)
            for _ts, _req, code, message in errors:
                lowered = message.lower()
                if code in _HIST_FATAL_CODES or (code == 162 and "permission" in lowered):
                    raise OperationalException(
                        f"IBKR rejected historical request ({context}): [{code}] {message}"
                    )
            if any(code == 162 and "pacing" in msg.lower() for _t, _r, code, msg in errors):
                wait = 30.0 * attempt
                logger.warning("IBKR pacing violation; backing off %.0fs (%s)", wait, context)
                if self._stop_event.wait(wait):
                    return []
                continue
            if elapsed >= self.hist_timeout - 1.0:
                logger.warning("IBKR never answered (%d/3): %s", attempt, context)
                continue
            return []  # genuinely no data in that window (weekend, before listing, ...)

        raise TemporaryError(
            f"IBKR did not answer the historical request after 3 attempts ({context}). "
            "Check the HMDS farm status in TWS/Gateway."
        )

    @staticmethod
    def _bars_to_frame(bars: list[Any], volume_fallback: float = 0.0) -> pd.DataFrame:
        """BarData -> DataFrame without ``util.df`` (polars in ib_async 3.x).

        ``volume_fallback`` replaces the missing (-1/0) volume of FX bars."""
        nan = float("nan")
        rows = []
        for bar in bars:
            volume = Interactivebrokersforex._as_float(getattr(bar, "volume", 0.0), 0.0)
            rows.append(
                (
                    getattr(bar, "date", None),
                    Interactivebrokersforex._as_float(getattr(bar, "open", None), nan),
                    Interactivebrokersforex._as_float(getattr(bar, "high", None), nan),
                    Interactivebrokersforex._as_float(getattr(bar, "low", None), nan),
                    Interactivebrokersforex._as_float(getattr(bar, "close", None), nan),
                    # MIDPOINT bars carry volume -1 (no volume for FX).
                    volume if volume > 0 else volume_fallback,
                )
            )
        df = pd.DataFrame(rows, columns=["date", "open", "high", "low", "close", "volume"])
        if df.empty:
            return df
        df["date"] = pd.to_datetime(df["date"], utc=True)
        return df.dropna(subset=["date", "open", "high", "low", "close"])

    def _fetch_bars_df(  # noqa: C901
        self,
        pair: str,
        timeframe: str,
        since_ms: int | None,
        limit: int,
        until_ms: int | None = None,
        drop_incomplete: bool = False,
    ) -> pd.DataFrame:
        """Fetch candles by walking backwards in IBKR-sized chunks.

        * ``since_ms`` given: every candle in ``[since_ms, until_ms or now]``
          (``limit`` is ignored — a download must not be truncated).
        * ``since_ms`` None: the most recent ``limit`` candles ending at
          ``until_ms`` / now.

        The previous implementation sent a *single* request whose duration was
        ``now - since`` (e.g. "3 Y" of 5-minute bars, always ending *now*), which
        IBKR's HMDS never answers — hence the 60 s timeouts and empty files.
        """
        self.validate_timeframes(timeframe)
        pair = self._normalise_pair_string(pair)
        columns = ["date", "open", "high", "low", "close", "volume"]
        empty = pd.DataFrame(columns=columns)

        bar_size, _minutes = self._TF_MAP[timeframe]
        tf_s = self._timeframe_seconds(timeframe)
        tf_ms = tf_s * 1000
        requested_limit = max(1, min(int(limit), 1_000_000))
        now_ms = int(time.time() * 1000)
        end_ms = min(int(until_ms), now_ms) if until_ms is not None else now_ms
        chunk_duration, chunk_s = self._chunk_spec(tf_s)

        self.ensure_connected()
        contract = self._qualified_contract(pair)
        head_ms = self._head_timestamp_ms(pair, contract)

        lower_ms = int(since_ms) if since_ms is not None else 0
        if head_ms is not None:
            lower_ms = max(lower_ms, head_ms)
        if lower_ms >= end_ms:
            return empty

        max_empty = max(2, math.ceil(21 * 86_400 / chunk_s))
        frames: list[pd.DataFrame] = []
        collected = 0
        empty_run = 0
        cursor_ms = end_ms
        first = until_ms is None or int(until_ms) >= now_ms
        requests = 0

        with self._hist_lock:
            while cursor_ms > lower_ms and not self.is_shutting_down:
                span_s = min(chunk_s, math.ceil((cursor_ms - lower_ms) / 1000))
                duration = chunk_duration if span_s >= chunk_s else self._format_ib_duration(span_s)
                end_arg = "" if first else self._ib_end_str(cursor_ms)
                first = False

                bars = self._request_bars(pair, contract, end_arg, duration, bar_size)
                requests += 1
                earliest_ms: int | None = None
                if bars:
                    frame = self._bars_to_frame(bars, self.synthetic_volume)
                    if not frame.empty:
                        frames.append(frame)
                        collected += len(frame)
                        earliest_ms = self._datetime_to_ms(frame["date"].min())

                if earliest_ms is None:
                    empty_run += 1
                    cursor_ms -= span_s * 1000
                else:
                    empty_run = 0
                    # IBKR counts durations in *trading* time (a "1 D" request
                    # ending on a holiday returns the previous session), so the
                    # window is not simply [end - duration, end].  Continue from
                    # the earliest bar actually received: no gaps, whatever the
                    # server does with the duration.
                    cursor_ms = (
                        earliest_ms if earliest_ms < cursor_ms else cursor_ms - span_s * 1000
                    )
                    if earliest_ms <= lower_ms:
                        break  # data now reaches back past the requested start

                if since_ms is None and collected >= requested_limit:
                    break
                if requests >= 20_000:
                    logger.warning("%s %s: giving up after %d requests.", pair, timeframe, requests)
                    break
                if empty_run >= max_empty:
                    logger.debug(
                        "%s %s: %d consecutive empty windows; stopping at %s.",
                        pair,
                        timeframe,
                        empty_run,
                        self._ms_to_datetime(cursor_ms).isoformat(),
                    )
                    break

        if not frames:
            logger.info("IBKR returned no %s %s bars (%d request(s)).", pair, timeframe, requests)
            return empty

        df = pd.concat(frames, ignore_index=True)
        if since_ms is not None:
            df = df[df["date"] >= pd.Timestamp(self._ms_to_datetime(int(since_ms)))]
        if until_ms is not None:
            df = df[df["date"] <= pd.Timestamp(self._ms_to_datetime(int(until_ms)))]
        df = df.sort_values("date").drop_duplicates("date").reset_index(drop=True)

        if since_ms is None and len(df) > requested_limit:
            df = df.iloc[-requested_limit:].copy()

        if drop_incomplete and not df.empty:
            last_open_ms = self._datetime_to_ms(df["date"].iloc[-1])
            if last_open_ms + tf_ms > now_ms:
                df = df.iloc[:-1].copy()

        logger.debug("IBKR %s %s: %d bars in %d request(s).", pair, timeframe, len(df), requests)
        self._report_gaps(pair, timeframe, df, tf_ms)
        return df[columns].reset_index(drop=True)

    def _report_gaps(self, pair: str, timeframe: str, df: pd.DataFrame, tf_ms: int) -> None:
        """Log gaps longer than 3 candles that are not the weekend closure.

        Such gaps are usually holidays or IBKR data holes; Freqtrade fills them
        with flat zero-volume candles."""
        if len(df) < 2 or tf_ms >= 86_400_000:
            return
        stamps = [self._datetime_to_ms(d) for d in df["date"]]
        unexpected: list[tuple[int, int]] = []
        for prev, nxt in pairwise(stamps):
            if (
                nxt - prev > 3 * tf_ms
                and self._market_state_at(self._ms_to_datetime(prev + tf_ms))[0]
            ):
                unexpected.append((prev, nxt))
        if unexpected:
            longest = max(unexpected, key=lambda g: g[1] - g[0])
            logger.info(
                "IBKR %s %s: %d gap(s) inside market hours (holidays or missing IBKR data); "
                "longest %.1fh from %s.",
                pair,
                timeframe,
                len(unexpected),
                (longest[1] - longest[0]) / 3_600_000,
                self._ms_to_datetime(longest[0]).strftime("%Y-%m-%d %H:%M UTC"),
            )

    # ------------------------------------------------------------------
    # Trades (public prints — limited on IBKR FX)
    # ------------------------------------------------------------------

    def fetch_trades(
        self,
        pair: str,
        since: int | None = None,
        since_ms: int | None = None,
        limit: int | None = None,
        params: dict | None = None,
    ) -> list[dict[str, Any]]:
        del pair, since, since_ms, limit, params
        # IDEALPRO does not expose a reliable public trade tape via TWS API
        # comparable to crypto exchanges.
        return []

    # ------------------------------------------------------------------
    # Market clock (IDEALPRO: Sunday 17:15 ET -> Friday 17:00 ET)
    # ------------------------------------------------------------------

    @staticmethod
    def _market_state_at(now: datetime) -> tuple[bool, float]:
        """(is_open, seconds_until_open) for an aware ``now``.

        IDEALPRO trades from Sunday 17:15 New York time to Friday 17:00 New
        York time.  The old code used fixed 22:00 UTC, which is an hour off
        during US daylight-saving time.  Exchange holidays are not modelled.
        """
        now = now.astimezone(UTC)
        zone: Any = _ET if _ET is not None else UTC
        local = now.astimezone(zone)
        weekday = local.weekday()  # Mon=0 … Sun=6
        minutes = local.hour * 60 + local.minute + local.second / 60.0
        open_m = 17 * 60 + 15
        close_m = 17 * 60
        closed = (
            (weekday == 4 and minutes >= close_m)
            or weekday == 5
            or (weekday == 6 and minutes < open_m)
        )
        if not closed:
            return True, 0.0
        days_to_sunday = (6 - weekday) % 7  # Fri->2, Sat->1, Sun->0
        open_local = datetime.combine(
            (local + timedelta(days=days_to_sunday)).date(), dtime(17, 15), tzinfo=zone
        )
        return False, max(0.0, (open_local - now).total_seconds())

    def is_market_open(self) -> tuple[bool, float]:
        """Return ``(is_open, seconds_until_open)``.

        NB: a tuple, so ``if not exchange.is_market_open():`` is always False.
        Use ``is_open, wait = exchange.is_market_open()`` or
        :meth:`market_is_open_now`.
        """
        state = self._market_state_at(datetime.now(UTC))
        self._market_open_cache = state
        return state

    @staticmethod
    def _format_duration(seconds: float) -> str:
        minutes = int(seconds // 60)
        days, rem = divmod(minutes, 1440)
        hours, mins = divmod(rem, 60)
        parts = (
            ([f"{days}d"] if days else []) + ([f"{hours}h"] if hours or days else []) + [f"{mins}m"]
        )
        return " ".join(parts)

    def market_is_quiet(self) -> bool:
        """True while closed, or within the reopen grace period."""
        now = datetime.now(UTC)
        if not self._market_state_at(now)[0]:
            return True
        grace = timedelta(seconds=self.reopen_grace_seconds)
        return not self._market_state_at(now - grace)[0]

    def announce_market_state(self) -> None:
        """Log market closed (+ reopen time) / reopened; cheap, call often."""
        now = datetime.now(UTC)
        is_open, wait = self._market_state_at(now)
        if is_open:
            if self._market_was_open is False:
                logger.info("Forex market is OPEN again (IDEALPRO). Trading resumes.")
            self._market_was_open = True
            return
        mono = time.monotonic()
        if self._market_was_open is not False or mono - self._last_closed_notice >= 3600.0:
            reopen = now + timedelta(seconds=wait)
            local = reopen.astimezone(_ET) if _ET is not None else reopen
            logger.warning(
                "Forex market is CLOSED. Opens in %s (%s UTC / %s New York). "
                "No new trades or candle updates until then.",
                self._format_duration(wait),
                reopen.strftime("%a %Y-%m-%d %H:%M"),
                local.strftime("%a %H:%M"),
            )
            self._last_closed_notice = mono
        self._market_was_open = False

    def market_is_open_now(self) -> bool:
        return self.is_market_open()[0]

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    def validate_config(self, config: dict) -> None:
        """Validate trading mode / timeframe and that a session exists.

        Do **not** call blocking IB RPCs here: connectivity was already
        established in ``__init__``.
        """
        self.validate_trading_mode_and_margin_mode(
            config.get("trading_mode", "spot"),
            config.get("margin_mode"),
            allow_none_margin_mode=True,
        )
        tf = config.get("timeframe", "1h")
        if tf:
            self.validate_timeframes([tf])

        # RunMode is an Enum; compare by value so the check actually applies.
        runmode = getattr(config.get("runmode"), "value", config.get("runmode"))
        ib = getattr(self, "ib", None)
        if (
            runmode in ("dry_run", "live", "worker", None)
            and ib is not None
            and not ib.isConnected()
        ):
            mode = "paper" if self.dry_run else "live"
            raise OperationalException(
                f"IBKR is not connected; cannot start {mode} trading. "
                f"Is TWS/IB Gateway (10.51+) running on {self.host}:{self.port}?"
            )

    # ------------------------------------------------------------------
    # Legacy local dry-run orders (ids "dry_run_*" from older adapter builds)
    # ------------------------------------------------------------------

    def _fetch_dry_order(self, order_id: str, pair: str) -> dict[str, Any]:
        with self._dry_order_lock:
            order = self._dry_orders.get(order_id)

        if not order and order_id.startswith("dry_run_"):
            try:
                from freqtrade.persistence import Order as PersistedOrder

                db_order = PersistedOrder.order_by_id(
                    order_id, self._normalise_pair_string(pair) if pair else None
                )
                if db_order is not None:
                    order = db_order.to_ccxt_object()
                    order["type"] = (order.get("type") or "limit").lower()
                    order["side"] = (
                        order.get("side") or getattr(db_order, "ft_order_side", None) or "buy"
                    ).lower()
                    order["amount"] = self._as_float(
                        order.get("amount") or getattr(db_order, "ft_amount", 0.0)
                    )
                    order["filled"] = self._as_float(order.get("filled"))
                    order["remaining"] = self._as_float(
                        order.get("remaining")
                        if order.get("remaining") is not None
                        else order["amount"] - order["filled"]
                    )
                    ft_price = getattr(db_order, "ft_price", 0.0)
                    order["price"] = (
                        self._as_float(order.get("price"))
                        if order.get("price") is not None
                        else self._as_float(ft_price if ft_price is not None else 0.0)
                    )
                    order["average"] = (
                        self._as_float(order["average"])
                        if order.get("average") is not None
                        else None
                    )
                    order.setdefault(
                        "symbol",
                        self._normalise_pair_string(pair) if pair else order.get("symbol"),
                    )
                    order.setdefault("cost", 0.0)
                    order.setdefault("fee", None)
                    with self._dry_order_lock:
                        self._dry_orders[order_id] = order
                    logger.info("Recovered dry-run order %s from Freqtrade persistence.", order_id)
            except Exception:
                logger.debug(
                    "Could not recover persisted dry-run order %s.",
                    order_id,
                    exc_info=True,
                )

        if not order:
            raise InvalidOrderException(f"Dry-run order {order_id} not found.")

        if order["status"] == "open" and order["type"] == "limit" and pair:
            try:
                ticker = self.fetch_ticker(pair)
            except Exception:
                return dict(order)
            bid = float(ticker.get("bid") or 0.0)
            ask = float(ticker.get("ask") or 0.0)
            fillable = (order["side"] == "buy" and ask > 0 and ask <= order["price"]) or (
                order["side"] == "sell" and bid > 0 and bid >= order["price"]
            )
            if fillable:
                fill_price = ask if order["side"] == "buy" else bid
                with self._dry_order_lock:
                    order["status"] = "closed"
                    order["filled"] = order["amount"]
                    order["remaining"] = 0.0
                    order["average"] = fill_price
                    order["cost"] = order["amount"] * fill_price
                    order["lastTradeTimestamp"] = int(time.time() * 1000)
        return dict(order)

    # ------------------------------------------------------------------
    # IB order helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _trade_error(trade: Trade) -> tuple[int, str]:
        """Last (errorCode, message) recorded in the trade log, if any."""
        for entry in reversed(list(getattr(trade, "log", []) or [])):
            code = int(getattr(entry, "errorCode", 0) or 0)
            if code:
                return code, str(getattr(entry, "message", "") or "")
        return 0, ""

    def _wait_for_10349_recovery(self, trade: Trade, pair: str, amount: float) -> None:
        if not any(
            getattr(entry, "errorCode", 0) == 10349 for entry in getattr(trade, "log", []) or []
        ):
            return
        order_id = getattr(trade.order, "orderId", 0)
        logger.warning(
            "IBKR order %s for %s reported Cancelled with error 10349; waiting for final state.",
            order_id,
            pair,
        )
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline and not self.is_shutting_down:
            time.sleep(0.25)
            status = str(getattr(trade.orderStatus, "status", "") or "")
            filled = self._as_float(getattr(trade.orderStatus, "filled", 0.0), 0.0)
            if filled > 0 or status in {"PreSubmitted", "Submitted", "Filled"}:
                logger.info(
                    "IBKR order %s for %s recovered from 10349 (status=%s filled=%s/%s).",
                    order_id,
                    pair,
                    status,
                    filled,
                    amount,
                )
                return

    def _normalize_trade(
        self,
        trade: Trade,
        pair: str,
        requested_rate: float | None = None,
    ) -> dict[str, Any]:
        status_raw = str(getattr(trade.orderStatus, "status", "unknown") or "unknown")
        status_key = status_raw.lower().replace(" ", "")
        normalized_status = self._ft_has["order_statuses"].get(status_key, "open")

        # ib_async 3.x leaves fill fields as None until the first update.
        filled = self._as_float(getattr(trade.orderStatus, "filled", 0.0), 0.0)
        amount = self._as_float(getattr(trade.order, "totalQuantity", 0.0), filled)
        remaining = max(0.0, amount - filled)
        avg = self._as_float(getattr(trade.orderStatus, "avgFillPrice", 0.0), 0.0)
        limit_price = self._as_float(getattr(trade.order, "lmtPrice", 0.0), 0.0)
        requested_price = requested_rate or limit_price or avg or None

        if filled >= amount > 0 and normalized_status not in {"canceled", "rejected"}:
            normalized_status = "closed"
            remaining = 0.0

        side = str(getattr(trade.order, "action", "BUY") or "BUY").lower()
        order_type = str(getattr(trade.order, "orderType", "LMT") or "LMT").lower()
        if order_type in {"mkt", "market"}:
            order_type = "market"
        elif order_type in {"lmt", "limit"}:
            order_type = "limit"

        symbol = pair or self._trade_pair(trade)
        cost = filled * avg if avg > 0 else 0.0
        tif = getattr(trade.order, "tif", None)
        oid = str(getattr(trade.order, "orderId", "") or "")

        log = list(getattr(trade, "log", []) or [])
        timestamp = self._datetime_to_ms(log[0].time) if log else None
        fills = list(getattr(trade, "fills", []) or [])
        last_trade_ts = (
            max(self._datetime_to_ms(f.execution.time) for f in fills) if fills else None
        )
        code, message = self._trade_error(trade)

        return {
            "id": oid,
            "clientOrderId": getattr(trade.order, "orderRef", None) or None,
            "symbol": symbol,
            "type": order_type,
            "side": side,
            "price": float(requested_price) if requested_price else None,
            "average": avg or None,
            "amount": amount,
            "filled": filled,
            "remaining": remaining,
            "status": normalized_status,
            "timestamp": timestamp,
            "lastTradeTimestamp": last_trade_ts,
            "datetime": (
                datetime.fromtimestamp(timestamp / 1000, UTC).isoformat() if timestamp else None
            ),
            "cost": cost,
            "fee": None,
            "timeInForce": tif,
            "info": {
                "ib_status": status_raw,
                "ib_perm_id": getattr(trade.order, "permId", None),
                "ib_error_code": code or None,
                "ib_message": message or None,
            },
        }

    def _trade_pair(self, trade: Trade) -> str:
        base = str(getattr(trade.contract, "symbol", "") or "").upper()
        quote = str(getattr(trade.contract, "currency", "") or "").upper()
        if base and quote:
            return f"{base}/{quote}"
        return ""

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _first_set(primary: dict, secondary: dict, key: str, default: Any = None) -> Any:
        """First non-None value (so ``0`` is a valid clientId)."""
        for source in (primary, secondary):
            value = source.get(key)
            if value is not None and value != "":
                return value
        return default

    @staticmethod
    def _as_float(value: Any, default: float = 0.0) -> float:
        try:
            if value is None or value == "":
                return default
            return float(value)  # also handles Decimal
        except (TypeError, ValueError):
            return default

    @staticmethod
    def _datetime_to_ms(value: Any) -> int:
        if value is None:
            return 0
        if isinstance(value, datetime):
            dt = value
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=UTC)
            return int(dt.timestamp() * 1000)
        ts = pd.Timestamp(value)
        if ts.tzinfo is None:
            ts = ts.tz_localize("UTC")
        else:
            ts = ts.tz_convert("UTC")
        return int(ts.timestamp() * 1000)

    @staticmethod
    def _ms_to_datetime(value: int) -> datetime:
        return datetime.fromtimestamp(value / 1000, UTC)

    @staticmethod
    def _round_to_increment(value: float, increment: float, mode: int | None = None) -> float:
        """Round to a multiple of ``increment``.

        ``mode``: ``None``/ROUND = nearest, ROUND_UP = up, ROUND_DOWN/TRUNCATE = down.
        """
        if increment <= 0:
            return float(value)
        ratio = float(value) / float(increment)
        if mode in (ROUND_DOWN, TRUNCATE) and mode is not None:
            units = math.floor(ratio + 1e-9)
        elif mode == ROUND_UP:
            units = math.ceil(ratio - 1e-9)
        else:
            units = math.floor(ratio + 0.5)
        return round(units * float(increment), 12)

    @staticmethod
    def _normalise_pair_string(pair: Any) -> str:
        if isinstance(pair, tuple):
            if not pair:
                raise ConfigurationError("Empty pair tuple received")
            pair = pair[0]
        if not isinstance(pair, str):
            raise ConfigurationError(
                f"Forex pair must be a string or Freqtrade pair tuple, got {pair!r}"
            )
        return pair.split(":", 1)[0].upper()  # drop ccxt settle suffix ("EUR/USD:USD")

    @classmethod
    def _split_pair(cls, pair: Any) -> tuple[str, str]:
        text = cls._normalise_pair_string(pair)
        if "/" not in text:
            raise ConfigurationError(f"Forex pair must be BASE/QUOTE, got {pair}")
        base, quote = text.split("/", 1)
        base = base.strip().upper()
        quote = quote.strip().upper()
        if len(base) < 3 or len(quote) < 3:
            raise ConfigurationError(f"Invalid forex pair currencies: {pair}")
        return base, quote

    def _parse_tif(self, value: str | None) -> str:
        key = str(value or "GTC").lower()
        try:
            return self._TIF_MAP[key]
        except KeyError as exc:
            raise ConfigurationError(
                f"Unsupported IBKR time-in-force {value}. Supported: {', '.join(self._TIF_MAP)}"
            ) from exc

    @classmethod
    def _idealpro_min_base(cls, base: str) -> float:
        return float(_IDEALPRO_MIN_BASE.get(base.upper(), 25_000.0))

    @classmethod
    def _default_price_tick(cls, pair: str) -> float:
        base, quote = cls._split_pair(pair)
        if base == "JPY" or quote == "JPY":
            return _DEFAULT_PRICE_TICK["JPY"]
        return _DEFAULT_PRICE_TICK["DEFAULT"]

    def _initial_candle_limit(self, timeframe: str) -> int:
        startup = int(self.config.get("startup_candle_count", 0) or 0)
        return max(200, startup + 50, 500 if timeframe == "1m" else 200)

    def _timeframe_seconds(self, timeframe: str) -> int:
        _bar, minutes = self._TF_MAP[timeframe]
        return int(minutes) * 60

    @staticmethod
    def _format_ib_duration(seconds: float) -> str:
        """Smallest IBKR durationStr that covers ``seconds``.

        IBKR requires durations over 365 days to be expressed in years.  Weeks
        and months are rounded up so the window is always covered ("M" is a
        calendar month: at least 28 days).
        """
        seconds = math.ceil(seconds)
        if seconds <= 0:
            return "3600 S"
        if seconds < 86_400:
            return f"{max(60, seconds)} S"
        days = math.ceil(seconds / 86_400)
        if days <= 6:
            return f"{days} D"
        if days <= 28:
            return f"{math.ceil(days / 7)} W"
        if days <= 360:
            return f"{math.ceil(days / 28)} M"
        return f"{math.ceil(days / 365)} Y"

    def _translate_ib_error(
        self, error: Exception, context: str
    ) -> ExchangeError | OperationalException:
        message = str(error)
        lower = message.lower()
        if any(token in lower for token in ("insufficient", "buying power", "not enough")):
            return InsufficientFundsError(f"{context}: {message}")
        if any(
            token in lower
            for token in (
                "not found",
                "order not found",
                "no security definition",
                "invalid contract",
            )
        ):
            return InvalidOrderException(f"{context}: {message}")
        if isinstance(error, TimeoutError) or any(
            token in lower
            for token in (
                "timeout",
                "timed out",
                "temporarily",
                "pacing",
                "rate limit",
                "too many requests",
                "connection",
                "not connected",
            )
        ):
            return TemporaryError(f"{context}: {message}")
        return OperationalException(f"{context}: {message}")


__all__ = ["Interactivebrokersforex"]
