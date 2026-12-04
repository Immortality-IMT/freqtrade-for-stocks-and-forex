# 🧠 Freqtrade for Stocks, Forex, and Immortality Coin

This fork of [Freqtrade](https://www.freqtrade.io/) adds support for:

- ✅ **Stocks**
- 🌍 **Forex**
- 🪙 **Immortality Coin** (trade our coin)

It stays in sync with upstream Freqtrade and allows **all your existing strategies to run without modification** on these new markets.

---

## ✅ Current Status

| Market                  | Backtesting      | Dry Run      | Live Trading       |
|-------------------------|------------------|--------------|--------------------|
| **Crypto**              | ✅               | ✅           | ✅                 |
| **Stocks**              | ✅               | ✅           | ❌ *(Untested)*    |
| **Forex**               | ❌ *(Limited)*   | ✅           | ❌ *(Untested)*    |
| **Immortality coin**    | ❌ *(Untested)*  | ✅           | ✅                 |

> ⚠️ **Live trading for Stocks and Forex has not been tested. Proceed with caution.**

---

## 🔧 Installation

Installation is identical to [Freqtrade](https://www.freqtrade.io/en/stable/installation/):

```plain
git clone https://github.com/Immortality-IMT/freqtrade-for-stocks-and-forex.git
cd freqtrade-for-stocks-and-forex
./setup.sh -i
```
```plain
source ./.venv/bin/activate
freqtrade create-userdir --userdir user_data
```

Sample configs and strategies are provided in the config_examples/ folder. Copy them to your user_data/ directory and run the test commands below.

### 📈 Stock Trading (via alpacastocks)

Setup

- Sign up at Alpaca
- Get your Paper Trading API keys
- Copy:
  - config_examples/stocks_config.json → user_data/
  - config_examples/TestAlpaca.py → user_data/strategies/
- Edit stocks_config.json to include your Alpaca API keys
- ✅ Use "USD" instead of "USDT" in your config. Example: "TSLA/USD"

```
Example Config Snippet

{
  "db_url": "sqlite:///tradesv3.stocks.dryrun.sqlite",
  "stake_currency": "USD",
  "fiat_display_currency": "USD",
  "exchange": {
    "name": "alpacastocks",
    "key": "your-api-key",
    "secret": "your-secret-key",
    "pair_whitelist": ["TSLA/USD"],
    "pair_blacklist": []
  },
  "pairlists": [
    {
      "method": "StaticPairList",
      "pairs": ["TSLA/USD"]
    }
  ]
}
```

Run Commands

```plain
freqtrade download-data --config user_data/stocks_config.json --timeframes 5m --timerange 20240101-20240201
```
```plain
freqtrade backtesting -c user_data/stocks_config.json -s SampleStrategy --timerange=20240101-20240201
```
```plain
freqtrade trade -c user_data/stocks_config.json -s TestAlpaca
```

### 🌍 Forex Trading (via interactivebrokers)

Setup

- Sign up at Interactive Brokers
- Download and install Trader Workstation (TWS):

  cd ~/Downloads
  chmod u+x tws-latest-linux-x64.sh
  ./tws-latest-linux-x64.sh

If TWS GUI is too small bug, edit the start menu launcher, (keep your path) with /home/x/Jts/tws -J-Dsun.java2d.uiScale=2 %U
You also have to add currency pairs to TWS and transfer funds to them by typing them into Order Entry using a dot, they must match the Freqtrade config currency pairs.

- In TWS settings:
  - Port: 4002 (paper) or 7497 (live)
  - Enable:
    - ActiveX & socket clients
    - Connections from localhost
  - Uncheck: Read-only API
- Ensure your base currency is USD
- Copy:
  - config_examples/forex_config.json → user_data/
  - config_examples/TestIB.py → user_data/strategies/

```
Example Config Snippet

{
  "db_url": "sqlite:///tradesv3.forex.dryrun.sqlite",
  "exchange": {
    "name": "interactivebrokers",
    "key": "",
    "secret": "",
    "pair_whitelist": [
      "EUR/USD", "GBP/USD", "JPY/USD", "AUD/USD", "CAD/USD",
      "CHF/USD", "NZD/USD", "EUR/GBP", "CNH/USD", "MXN/USD"
    ],
    "pair_blacklist": []
  },
  "pairlists": [
    {
      "method": "StaticPairList",
      "pairs": [
        "EUR/USD", "GBP/USD", "JPY/USD", "AUD/USD", "CAD/USD",
        "CHF/USD", "NZD/USD", "EUR/GBP", "CNH/USD", "MXN/USD"
      ]
    }
  ]
}
```

Run Commands

```plain
freqtrade download-data --config user_data/forex_config.json --timeframes 5m --timerange 20240101-20240201
```
```plain
freqtrade backtesting -c user_data/forex_config.json -s SampleStrategy --timerange=20240101-20240201
```
```plain
freqtrade trade -c user_data/forex_config.json -s TestIB
```

### 🪙 Immortality Coin (Crypto Wallet Trading)

Trade Immortality Coin directly from your wallet using any Freqtrade-compatible strategy.

Setup

- Sign up at NodeReal.io
- Obtain an API key
- Edit immortality_config.json in config_examples/:
  - Add your public key, private key, and NodeReal API key
- Copy:
  - config_examples/immortality_config.json → user_data/
  - config_examples/TestIMT.py → user_data/strategies/

Run Command

```plain
freqtrade trade -c user_data/immortality_config.json -s TestIMT
```

### ⚠️ Notes and Differences

- Decimal precision:
  - Crypto uses 8 decimals
  - Stocks & Forex typically use 2 decimals
- Exchange data limits:
  - Historical data may require paid subscriptions (especially for Forex)
- Market hours:
  - Stocks & Forex markets are not 24/7
  - Exchanges “sleep” during off-hours and resume before open

### 🧪 FreqUI Integration

Check out the stock and forex display in FreqUI — all additional markets integrate seamlessly with the UI!

=======

# ![freqtrade](https://raw.githubusercontent.com/freqtrade/freqtrade/develop/docs/assets/freqtrade_poweredby.svg)

[![Freqtrade CI](https://github.com/freqtrade/freqtrade/actions/workflows/ci.yml/badge.svg?branch=develop)](https://github.com/freqtrade/freqtrade/actions/workflows/ci.yml)
[![DOI](https://joss.theoj.org/papers/10.21105/joss.04864/status.svg)](https://doi.org/10.21105/joss.04864)
[![codecov](https://codecov.io/gh/freqtrade/freqtrade/branch/develop/graph/badge.svg?token=AD5BG3ATKI)](https://codecov.io/gh/freqtrade/freqtrade)
[![Documentation](https://readthedocs.org/projects/freqtrade/badge/)](https://www.freqtrade.io)
[![Discord Server](https://img.shields.io/badge/Freqtrade_Discord-4E4E4E?logo=discord)](https://discord.gg/p7nuUNVfP7)

Freqtrade is a free and open source crypto trading bot written in Python. It is designed to support all major exchanges and be controlled via Telegram or webUI. It contains backtesting, plotting and money management tools as well as strategy optimization by machine learning.

![freqtrade](https://raw.githubusercontent.com/freqtrade/freqtrade/develop/docs/assets/freqtrade-screenshot.png)

## Disclaimer

This software is for educational purposes only. Do not risk money which
you are afraid to lose. USE THE SOFTWARE AT YOUR OWN RISK. THE AUTHORS
AND ALL AFFILIATES ASSUME NO RESPONSIBILITY FOR YOUR TRADING RESULTS.

Always start by running a trading bot in Dry-Run and do not engage money
before you understand how it works and what profit/loss you should
expect.

We strongly recommend you to have coding and Python knowledge. Do not
hesitate to read the source code and understand the mechanism of this bot.

## Supported Exchange marketplaces

Please read the [exchange-specific notes](https://www.freqtrade.io/en/stable/exchanges/) to learn about special configurations that maybe needed for each exchange.

### Supported Spot Exchanges

- [X] [Binance](https://www.binance.com/)
- [X] [BingX](https://bingx.com/invite/0EM9RX)
- [X] [Bitget](https://www.bitget.com/)
- [X] [Bybit EU](https://bybit.eu/)
- [X] [Bybit](https://bybit.com/)
- [X] [Gate EU](https://www.gate.com/en-eu)
- [X] [Gate](https://www.gate.com/ref/6266643)
- [X] [HTX](https://www.htx.com/)
- [X] [Hyperliquid](https://hyperliquid.xyz/) (A decentralized exchange, or DEX)
- [X] [Kraken](https://kraken.com/)
- [X] [MyOKX](https://okx.com/) (OKX EEA)
- [X] [OKX](https://okx.com/)
- [ ] [potentially many others](https://github.com/ccxt/ccxt/). _(We cannot guarantee they will work)_

### Supported Futures Exchanges

- [X] [Binance](https://www.binance.com/)
- [X] [Bitget](https://www.bitget.com/)
- [X] [Bybit](https://bybit.com/)
- [X] [Gate](https://www.gate.com/ref/6266643)
- [X] [Hyperliquid](https://hyperliquid.xyz/) (A decentralized exchange, or DEX)
- [X] [Kraken](https://www.kraken.com/features/futures)
- [X] [OKX](https://okx.com/)

Please make sure to read the [exchange specific notes](https://www.freqtrade.io/en/stable/exchanges/), as well as the [trading with leverage](https://www.freqtrade.io/en/stable/leverage/) documentation before diving in.

### Community tested

Exchanges confirmed working by the community:

- [X] [Bitvavo](https://bitvavo.com/)
- [X] [Kucoin](https://www.kucoin.com/)

## Documentation

We invite you to read the bot documentation to ensure you understand how the bot is working.

Please find the complete documentation on the [freqtrade website](https://www.freqtrade.io).

## Features

- [x] **Based on Python 3.12+**: For botting on any operating system - Windows, macOS and Linux.
- [x] **Persistence**: Persistence is achieved through sqlite.
- [x] **Dry-run**: Run the bot without paying money.
- [x] **Backtesting**: Run a simulation of your buy/sell strategy.
- [x] **Strategy Optimization by machine learning**: Use machine learning to optimize your buy/sell strategy parameters with real exchange data.
- [X] **Adaptive prediction modeling**: Build a smart strategy with FreqAI that self-trains to the market via adaptive machine learning methods. [Learn more](https://www.freqtrade.io/en/stable/freqai/)
- [x] **Whitelist crypto-currencies**: Select which crypto-currency you want to trade or use dynamic whitelists.
- [x] **Blacklist crypto-currencies**: Select which crypto-currency you want to avoid.
- [x] **Builtin WebUI**: Builtin web UI to manage your bot.
- [x] **Manageable via Telegram**: Manage the bot with Telegram.
- [x] **Display profit/loss in fiat**: Display your profit/loss in fiat currency.
- [x] **Performance status report**: Provide a performance status of your current trades.

## Quick start

Please refer to the [Docker Quickstart documentation](https://www.freqtrade.io/en/stable/docker_quickstart/) on how to get started quickly.

For further (native) installation methods, please refer to the [Installation documentation page](https://www.freqtrade.io/en/stable/installation/).

## Basic Usage

### Bot commands

```
usage: freqtrade [-h] [-V]
                 {trade,create-userdir,new-config,show-config,new-strategy,download-data,convert-data,convert-trade-data,trades-to-ohlcv,list-data,backtesting,backtesting-show,backtesting-analysis,edge,hyperopt,hyperopt-list,hyperopt-show,list-exchanges,list-markets,list-pairs,list-strategies,list-hyperoptloss,list-freqaimodels,list-timeframes,show-trades,test-pairlist,convert-db,install-ui,plot-dataframe,plot-profit,webserver,strategy-updater,lookahead-analysis,recursive-analysis}
                 ...

Free, open source crypto trading bot

positional arguments:
  {trade,create-userdir,new-config,show-config,new-strategy,download-data,convert-data,convert-trade-data,trades-to-ohlcv,list-data,backtesting,backtesting-show,backtesting-analysis,edge,hyperopt,hyperopt-list,hyperopt-show,list-exchanges,list-markets,list-pairs,list-strategies,list-hyperoptloss,list-freqaimodels,list-timeframes,show-trades,test-pairlist,convert-db,install-ui,plot-dataframe,plot-profit,webserver,strategy-updater,lookahead-analysis,recursive-analysis}
    trade               Trade module.
    create-userdir      Create user-data directory.
    new-config          Create new config
    show-config         Show resolved config
    new-strategy        Create new strategy
    download-data       Download backtesting data.
    convert-data        Convert candle (OHLCV) data from one format to
                        another.
    convert-trade-data  Convert trade data from one format to another.
    trades-to-ohlcv     Convert trade data to OHLCV data.
    list-data           List downloaded data.
    backtesting         Backtesting module.
    backtesting-show    Show past Backtest results
    backtesting-analysis
                        Backtest Analysis module.
    hyperopt            Hyperopt module.
    hyperopt-list       List Hyperopt results
    hyperopt-show       Show details of Hyperopt results
    list-exchanges      Print available exchanges.
    list-markets        Print markets on exchange.
    list-pairs          Print pairs on exchange.
    list-strategies     Print available strategies.
    list-hyperoptloss   Print available hyperopt loss functions.
    list-freqaimodels   Print available freqAI models.
    list-timeframes     Print available timeframes for the exchange.
    show-trades         Show trades.
    test-pairlist       Test your pairlist configuration.
    convert-db          Migrate database to different system
    install-ui          Install FreqUI
    plot-dataframe      Plot candles with indicators.
    plot-profit         Generate plot showing profits.
    webserver           Webserver module.
    strategy-updater    updates outdated strategy files to the current version
    lookahead-analysis  Check for potential look ahead bias.
    recursive-analysis  Check for potential recursive formula issue.

options:
  -h, --help            show this help message and exit
  -V, --version         show program's version number and exit
```

### Telegram RPC commands

Telegram is not mandatory. However, this is a great way to control your bot. More details and the full command list on the [documentation](https://www.freqtrade.io/en/stable/telegram-usage/)

- `/start`: Starts the trader.
- `/stop`: Stops the trader.
- `/stopentry`: Stop entering new trades.
- `/status <trade_id>|[table]`: Lists all or specific open trades.
- `/profit [<n>]`: Lists cumulative profit from all finished trades, over the last n days.
- `/profit_long [<n>]`: Lists cumulative profit from all finished long trades, over the last n days.
- `/profit_short [<n>]`: Lists cumulative profit from all finished short trades, over the last n days.
- `/forceexit <trade_id>|all`: Instantly exits the given trade (Ignoring `minimum_roi`).
- `/fx <trade_id>|all`: Alias to `/forceexit`
- `/performance`: Show performance of each finished trade grouped by pair
- `/balance`: Show account balance per currency.
- `/daily <n>`: Shows profit or loss per day, over the last n days.
- `/help`: Show help message.
- `/version`: Show version.


## Development branches

The project is currently setup in two main branches:

- `develop` - This branch has often new features, but might also contain breaking changes. We try hard to keep this branch as stable as possible.
- `stable` - This branch contains the latest stable release. This branch is generally well tested.
- `feat/*` - These are feature branches, which are being worked on heavily. Please don't use these unless you want to test a specific feature.

## Support

### Help / Discord

For any questions not covered by the documentation or for further information about the bot, or to simply engage with like-minded individuals, we encourage you to join the Freqtrade [discord server](https://discord.gg/p7nuUNVfP7).

### [Bugs / Issues](https://github.com/freqtrade/freqtrade/issues?q=is%3Aissue)

If you discover a bug in the bot, please
[search the issue tracker](https://github.com/freqtrade/freqtrade/issues?q=is%3Aissue)
first. If it hasn't been reported, please
[create a new issue](https://github.com/freqtrade/freqtrade/issues/new/choose) and
ensure you follow the template guide so that the team can assist you as
quickly as possible.

For every [issue](https://github.com/freqtrade/freqtrade/issues/new/choose) created, kindly follow up and mark satisfaction or reminder to close issue when equilibrium ground is reached.

--Maintain github's [community policy](https://docs.github.com/en/site-policy/github-terms/github-community-code-of-conduct)--

### [Feature Requests](https://github.com/freqtrade/freqtrade/labels/enhancement)

Have you a great idea to improve the bot you want to share? Please,
first search if this feature was not [already discussed](https://github.com/freqtrade/freqtrade/labels/enhancement).
If it hasn't been requested, please
[create a new request](https://github.com/freqtrade/freqtrade/issues/new/choose)
and ensure you follow the template guide so that it does not get lost
in the bug reports.

### [Pull Requests](https://github.com/freqtrade/freqtrade/pulls)

Feel like the bot is missing a feature? We welcome your pull requests!

Please read the
[Contributing document](https://github.com/freqtrade/freqtrade/blob/develop/CONTRIBUTING.md)
to understand the requirements before sending your pull-requests.

Coding is not a necessity to contribute - maybe start with improving the documentation?
Issues labeled [good first issue](https://github.com/freqtrade/freqtrade/labels/good%20first%20issue) can be good first contributions, and will help get you familiar with the codebase.

**Note** before starting any major new feature work, *please open an issue describing what you are planning to do* or talk to us on [discord](https://discord.gg/p7nuUNVfP7) (please use the #dev channel for this). This will ensure that interested parties can give valuable feedback on the feature, and let others know that you are working on it.

**Important:** Always create your PR against the `develop` branch, not `stable`.

## Requirements

### Up-to-date clock

The clock must be accurate, synchronized to a NTP server very frequently to avoid problems with communication to the exchanges.

### Minimum hardware required

To run this bot we recommend you a cloud instance with a minimum of:

- Minimal (advised) system requirements: 2GB RAM, 1GB disk space, 2vCPU

### Software requirements

- [Python >= 3.12](http://docs.python-guide.org/en/latest/starting/installation/)
- [pip](https://pip.pypa.io/en/stable/installing/)
- [git](https://git-scm.com/book/en/v2/Getting-Started-Installing-Git)
- [TA-Lib](https://ta-lib.github.io/ta-lib-python/)
- [virtualenv](https://virtualenv.pypa.io/en/stable/how-to/install.html) (Recommended)
- [Docker](https://www.docker.com/products/docker) (Recommended)


## Additional features

### Position stacking: `allow_multiple_positions`

Normally Freqtrade holds **one** trade per pair. With

```json
"allow_multiple_positions": true
```

the bot may open additional, separate trades in a pair that already has an open trade. This works in live
and dry-run trading (it is not the same as backtesting's `--enable-position-stacking`).

After each new trade opens, the pair is **barred from new entries** until a cooldown has passed. A pair is
also barred while any of its orders is still open (unfilled limit entry, pending stoploss, ...). Only entries
are affected; exits, stoplosses and order handling keep working for every open trade.

```json
"position_cooldown_minutes": 15
```

`position_cooldown_minutes` (default `15`) is the length of that bar. It can also be set in the strategy as
`position_cooldown_minutes = 15`; the config value wins if both are set.

The cooldown counts from the opening time of the pair's **most recent open trade**. Once that trade is closed
it no longer counts.

### Exchange stacking: `allow_multiple_exchanges`

```json
"exchange": { "name": "binance", ... },
"additional_exchanges": [
  { "name": "kraken", "key": "...", "secret": "..." },
  { "name": "bybit",  "key": "...", "secret": "..." }
],
"allow_multiple_positions": true,
"allow_multiple_exchanges": true,
"position_cooldown_minutes": 15
```

With this on, every new trade is placed on the exchange that **currently holds the fewest open trades of that
pair** (ties go to the order in the config). Positions are spread round-robin: A, B, C, A, B, C, ...
An exchange that closes its trade becomes the preferred choice again. If the chosen exchange cannot fund the
stake, the next one is tried. Stoploss, exits and order management for a trade always run on the exchange that
trade was opened on.

`exchange` (the first block) is the primary exchange: it supplies candles, pairlists and signals.
`additional_exchanges` are only used to place and manage trades. `allow_multiple_exchanges` requires
`allow_multiple_positions`.

### Multiple wallets on one exchange (for example PancakeSwap)

Wallets behave exactly like extra exchanges: a pair is spread round-robin over them, wallet 1, wallet 2,
wallet 3, then back to wallet 1, and each trade is managed and sold with the wallet it was opened with. Each
wallet is one entry with its own `key` and `secret` (public address and private key). Give each a `"label"`:

```json
"exchange": { "name": "immortality", "label": "wallet1", "key": "<ADDRESS 1>", "secret": "<PRIVATE KEY 1>", "api_key": "<NODEREAL KEY>", ... },
"additional_exchanges": [
  { "name": "immortality", "label": "wallet2", "key": "<ADDRESS 2>", "secret": "<PRIVATE KEY 2>", "api_key": "<NODEREAL KEY>" },
  { "name": "immortality", "label": "wallet3", "key": "<ADDRESS 3>", "secret": "<PRIVATE KEY 3>", "api_key": "<NODEREAL KEY>" }
],
"allow_multiple_positions": true,
"allow_multiple_exchanges": true
```

Every wallet entry needs the same fields as a single-wallet config (`name`, `key`, `secret` and the NodeReal
`api_key`). Each wallet makes its own price and balance calls to the node, so the node traffic grows with the number
of wallets; `price_cache_ttl` and `balance_cache_ttl` in the config reduce it. Each live wallet also needs BNB for gas. Labels are
only needed when the same exchange name appears more than once. The first (`exchange`) wallet may omit its
label; its label is then the exchange name, so existing trades keep working. Never share or commit real keys.
If a trade's label is later removed from the config, the bot logs a warning and falls back to the primary wallet.

### How the two settings work together

A new trade needs three things: an entry signal from the strategy, a pair that is not in cooldown, and an
exchange with funds. The cooldown decides **how fast** trades follow each other; exchange stacking decides
**where** each one goes.

| `position_cooldown_minutes` | What you get | Example |
|---|---|---|
| Low (e.g. `1`-`15`) | **Spreading one build-up across exchanges.** While the signal stays on, trades open one after another within minutes, each on the next exchange. | 4 exchanges, `stake_amount` 250, `max_open_trades` 4: about 1000 is deployed as 4 trades of 250, one per exchange. |
| High (e.g. `1440` = 1 day, `43200` = 30 days) | **Spreading repeated entries over time and exchanges** (a simple DCA-style schedule). One entry per interval, each on the next exchange; the strategy is tested again each interval. | 3 exchanges, cooldown `43200`: month 1 on A, month 2 on B, month 3 on C, month 4 on A again (A now holds two trades). |
| `0` | No bar at all. A new trade can open on every bot loop (every few seconds) while the signal is on, until `max_open_trades` is reached. Rarely what you want. | |

The strategy signal is still the gate. A long cooldown only says when the pair may be entered **again**; the
next entry happens on the first candle after the cooldown where the strategy signals.

### Essential settings and sizing

- `stake_amount` is the size of **one trade**, which sits on one exchange. Nothing is divided automatically.
- `max_open_trades` is a **global** cap on open trades across all exchanges and all pairs. Total exposure is
  at most `stake_amount x max_open_trades`.
- Exchange stacking does not limit how many trades a pair can hold. Only `max_open_trades` (or a limit in your
  strategy, for example in `confirm_trade_entry`) stops the stacking. To spread one pair over N exchanges, set
  `max_open_trades = N` for one pair, or `N x number_of_pairs` for several.
- Each exchange (wallet) needs enough free balance for `stake_amount`. Live, balances are checked per exchange. In
  dry-run there is one shared simulated balance: `dry_run_wallet` minus the open trades of all exchanges together.
- For ordinary exchanges (for example kraken or bybit), set `"enable_ws": false` in every entry of
  `additional_exchanges`. They are only used to place and manage orders, so they do not need websocket streams,
  and some exchanges log websocket errors (timeouts, unsupported order book depth) that are harmless but noisy.
  Freqtrade then uses the normal REST API for them. It is not needed for the `immortality` wallets.
- Use the **same pair name and stake currency** on every exchange. The pair must exist on all of them.
- Every venue needs a unique name. Different exchanges are told apart by their exchange name. Several wallets or
  accounts on the **same** exchange need a unique `"label"` each (see Multiple wallets below); without one the bot
  refuses to start. The label is saved on every trade, so keep it unchanged while trades are open.
- Exits are decided by your strategy, and there are two ways to do it:
  - **Sell everything at once.** Use the normal pair-wide exit signal (`exit_long`). All open trades of the
    pair are sold immediately, each on its own exchange. Freqtrade ignores an exit signal on a candle that
    also has an entry signal, so make sure the strategy does not signal an entry on that candle.
  - **Sell only the trade that meets a condition.** Never set `exit_long`; decide in `custom_exit`, which is
    called per trade and receives the trade (including `trade.exchange`, `open_date`, `open_rate`). Return a
    reason only for the trade you want to close, for example the oldest or the most profitable one.
  Keep `use_exit_signal = True` in both cases: Freqtrade only uses `exit_long` and calls `custom_exit` when it
  is on. Stoploss, ROI and trailing stop already apply per trade.

### Console messages

When more than one exchange is configured the log shows lines starting with `[multi-exchange]`: the exchange
choice before each entry, and the open trades per exchange after every entry, exit order and fill.

```
[multi-exchange] IMT/BNB open per exchange: {'binance': 1, 'kraken': 0, 'bybit': 0} -> trying kraken first
[multi-exchange] ENTRY IMT/BNB placed on kraken. Open trades -> binance: #1 IMT/BNB | kraken: #2 IMT/BNB | bybit: -
```

### Known limits

Pair locks and the cooldown are global: a trade or a stoploss lock on one exchange applies to the pair on all
exchanges. Candles and pairlists come from the primary exchange only, and `/balance` shows the primary
exchange's wallet only.
