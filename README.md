# factorlab

Multi-factor equity research built to be honest about what it can and can't show:

1. **Point-in-time fundamentals** from SEC EDGAR, so a backtest only ever sees
   numbers that had actually been filed by that date.
2. **Historical backtest** (WRDS: CRSP / Compustat / I/B/E/S) to measure whether
   there is an edge after costs.
3. **Alpaca paper trading** to check that the live system does what the backtest
   assumed.

The research question, signal definitions and evaluation rules are fixed in
[docs/research_plan.md](docs/research_plan.md) before any results are looked at.

## Status

| Component | State |
|---|---|
| EDGAR client (rate-limited, retrying) | done |
| Ticker → CIK universe | done |
| Company facts download + parquet cache | done |
| Point-in-time values and TTM (trailing twelve months) | done |
| Alpaca paper connection check | done |
| Alpaca daily prices (raw, split-adjusted, total return) | done |
| Split-aware point-in-time market cap | done |
| Universe ranking (top N by market cap, liquidity screen) | done |
| SEC submissions (SIC sectors, 8-K earnings dates) | done |
| Factor engine (5 signals, sector-neutral scores, composite) | done |
| Portfolio construction (correlation screen, hold-rank buffer, capacity caps, variants B/C/D) | done |
| Backtester (costs, FF5+Mom alpha, Deflated Sharpe, trial log, holdout lock) | done |
| WRDS adapter (CRSP / Compustat / I/B/E/S) | connected; 1995–2024 data downloaded and checked, backtests next |
| Live paper runner (plan / trade / status / reconcile) | done |

## Setup

Requires [uv](https://docs.astral.sh/uv/).

```powershell
uv sync
Copy-Item .env.example .env   # then edit .env with your own values
```

The project is pinned to Python 3.12 (`.python-version`); uv downloads it if needed.
On Windows, keep the project in a short path (e.g. `C:\dev\factorlab`): deep
paths exceed the 260-character limit and break package installs such as NumPy.

In `.env`, set `SEC_USER_AGENT` to your name and email (SEC's fair-access rule),
and your Alpaca **paper** keys. The code refuses to connect to a live Alpaca account.

## Usage

```powershell
# Check your Alpaca paper account is reachable
uv run python scripts/check_alpaca.py

# Download the SEC ticker -> CIK map (NYSE + Nasdaq)
uv run python scripts/fetch_universe.py

# Download company facts for some tickers (cached for 7 days)
uv run python scripts/fetch_facts.py AAPL MSFT NVDA

# Point-in-time fundamentals snapshot as of a date
uv run python scripts/snapshot.py AAPL MSFT NVDA --as-of 2024-06-30

# Build the full universe (first run: ~15 min of SEC downloads + Alpaca prices)
uv run python scripts/fetch_facts.py --all
uv run python scripts/fetch_prices.py --all
uv run python scripts/build_universe.py --as-of 2026-12-18 --top 1000

# Score it (run fetch_submissions after fetch_facts, not alongside: SEC rate limit)
uv run python scripts/fetch_submissions.py --all
uv run python scripts/compute_factors.py --as-of 2026-12-18

# Target portfolio (no orders placed). Variants: --downside-corr (D), --aum 1e9 (C)
uv run python scripts/build_portfolio.py --as-of 2026-12-18

# Backtest. Any period touching the holdout (2015+) is refused unless --final;
# --diagnostics-only checks mechanics (turnover, costs, gaps) without returns.
uv run python scripts/run_backtest.py --start 2019-01-01 --end 2026-11-30 --diagnostics-only
# Turnover variants: --surprise-decay (E), --smooth 3 (F), --hold-rank 60 (G)

# Every registered variant on 2000-2014 (WRDS), resumable; each is logged as a trial
uv run python scripts/run_variants.py

# Re-cost the latest recorded run at 10 and 20 bps half-spread (records no trial)
uv run python scripts/cost_check.py

# Which signal drives turnover (scores and holdings only, no returns)
uv run python scripts/turnover_attribution.py

# Tests
uv run pytest
```

## Historical data (WRDS)

The research backtest uses CRSP (prices, delisting returns), Compustat (quarterly
fundamentals) and I/B/E/S (earnings forecasts) through the same engine as the live
runner: only the data source changes (`--source wrds`). Once your WRDS account is
approved, add `WRDS_USERNAME=...` to `.env`, then:

```powershell
uv sync --extra wrds                      # installs the PostgreSQL driver
uv run python scripts/wrds_check.py       # finds every table; prompts for password + Duo
uv run python scripts/fetch_wrds.py       # 1995-2025 extracts into DATA_DIR/wrds (resumable)
uv run python scripts/run_backtest.py --source wrds --start 2000-01-01 --end 2014-12-31
```

All table and column names live in `src/factorlab/wrds/schema.py`; `wrds_check.py`
reports any that don't match. How the data is used (fixed in the research plan):

- **Universe:** CRSP common shares (share codes 10/11) on NYSE, NYSE American and
  Nasdaq, no blank-check companies; market cap sums a company's share classes; the most
  liquid class trades. Stocks are keyed by permno, since tickers get reused.
- **Returns:** CRSP total returns including delisting returns; a missing return for a
  performance delisting is set to -30% (Shumway 1997).
- **Fundamentals:** a quarter is known from its 10-Q/10-K filing date (or 90 days after
  quarter end if unknown); flows are the sum of the last four known quarters.
- **Surprise:** SUE from I/B/E/S, the actual minus the last median forecast before the
  announcement, over the prior day's price. The live runner uses the price-reaction proxy.

## Turnover findings (diagnostics only)

These come from diagnostics-only runs on EDGAR + Alpaca data (monthly, 2019-02 to
2026-11, $10M AUM). That period lies inside the holdout, so **no returns were
computed**: only turnover, modelled costs and how the scores move.

**Turnover was too high, so a buffer was added.** With a strict top-30 cut the
portfolio turned over 480% a year (one-way), a modelled cost drag of 164 bps a year.
A holding is now kept until its rank falls below 45 (1.5× the holding count),
chosen from that diagnostic alone:

| Rule | Annual turnover | Cost drag |
|---|---|---|
| Top 30, no buffer | 480% | 164 bps |
| Keep holdings ranked ≤ 45 (default) | 377% | 131 bps |

**Two signals cause most of what remains.** For each holding sold because its rank
fell below 45, `scripts/turnover_attribution.py` splits the fall in its composite
score exactly into each signal's contribution:

| Signal | Weight | Month-on-month rank correlation | Turnover of a top 30 on this signal alone | Share of the score drop in sold names |
|---|---|---|---|---|
| Surprise | 15% | 0.65 | 554% | **45%** |
| Momentum | 30% | 0.89 | 453% | **41%** |
| Value | 20% | 0.96 | 301% | 5% |
| Cash quality | 20% | 0.97 | 161% | 5% |
| Low downside | 15% | 0.99 | 152% | 4% |

87% of sales were rank drops; the rest were names leaving the universe (6%) or
failing the correlation screen (7%). Surprise resets every earnings season and
momentum moves monthly; both are known to work over short horizons, so some of this
turnover is the price of the signal rather than noise.

**What happens next.** The signal weights stay as fixed in the research plan.
Three turnover controls are registered (variants E–G in
[docs/research_plan.md](docs/research_plan.md)) and will be compared net of costs on
WRDS 2000–2014, the development period, where returns may be looked at:

- **E:** the surprise score fades linearly to zero over 100 days instead of dropping out
- **F:** each signal's score is averaged over the last 3 month-ends
- **G:** wider buffer, keeping holdings ranked ≤ 60

At most one is carried into the single holdout run, and every variant tried counts
as a trial in the Deflated Sharpe Ratio.

## How market cap works

`market cap = raw close × share count × f(d) / f(t)`, where the share count was
reported for date *d*, priced on date *t*, and `f = raw close / split-adjusted close`.
The factor corrects for splits between the two dates (e.g. NVIDIA's 10:1 split in
June 2024, when the latest filed count was still pre-split).

The share count is the most recent of: cover-page shares (`dei`), balance-sheet
shares, or quarterly weighted-average diluted shares. The last covers multi-class
companies such as Meta that report nothing else without per-class detail. For
companies with several listed classes (GOOGL/GOOG), the most liquid one is the
trading line.

## Live paper trading (monthly)

| When | Command |
|---|---|
| Last trading day of the month, after 16:20 ET | `uv run python scripts/live.py plan` |
| Next trading day, before 15:45 ET | `uv run python scripts/live.py trade` (dry run), then `--submit` |
| That evening | `uv run python scripts/live.py reconcile` |
| Any time | `uv run python scripts/live.py status` |

To run `plan`, the dry-run `trade` and `reconcile` automatically on weekdays
(calendar-aware: they do nothing on days with nothing to do), register Windows
scheduled tasks from the project folder. `--submit` is never scheduled.

```powershell
powershell -ExecutionPolicy Bypass -File scripts\register_tasks.ps1          # add
powershell -ExecutionPolicy Bypass -File scripts\register_tasks.ps1 -Remove  # remove
```

Output goes to `<DATA_DIR>\live\logs\<command>.log`.

Orders are market-on-close, so live fills happen at the same price the backtest
assumes (next day's close), and `reconcile` measures any slippage against it.
Safety: paper accounts only; no order above 15% of equity; no margin; whole shares;
refuses after the 15:45 ET cutoff or while another plan's orders are open; order IDs
are deterministic, so re-running `trade --submit` can't place duplicates.

## How point-in-time works

SEC `companyfacts` lists every value a company reported, with the period it covers
(`start`/`end`) and the date it was **filed**. For an as-of date *t*:

- Only facts with `filed <= t` are visible. If a number was later restated, the
  version visible at *t* is the latest one filed by *t*.
- **Balance sheet items** (instants): the most recent period end.
- **Flow items** (revenue, net income, cash flow) as **TTM**: 10-Qs report
  year-to-date figures, especially for cash flow, so
  `TTM = last fiscal year + current YTD − prior-year YTD`.
- Values whose period ended more than 300 days before *t* are treated as stale.
- Companies switch XBRL tags over time (e.g. `Revenues` →
  `RevenueFromContractWithCustomerExcludingAssessedTax`). Each field lists fallback
  tags and uses whichever has the most recent data.

## Known limitations

- `companyfacts` excludes values reported only with dimensions (e.g. per share
  class). Market cap falls back to balance-sheet or diluted-average shares, but
  Berkshire Hathaway has no usable count and drops out of the universe.
- The SEC ticker map lists today's tickers only, so the live universe has
  survivorship bias. Fine for paper trading; the backtest uses CRSP.
- Alpaca price history starts in 2016.
- Foreign filers using IFRS (20-F / 40-F) aren't covered.
- Bank and insurance financial statements don't fit the cash-quality signal.

## Data licensing

- SEC EDGAR data is public.
- WRDS data is licensed for academic use only: it must never be committed,
  shared, or used after access ends. `data/` is git-ignored.
