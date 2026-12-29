# Research plan (pre-registration)

> Write this down **before** looking at backtest results, and commit it. Any later
> change goes in the changelog at the bottom with a date and a reason. This is what
> separates a research process from curve fitting.

## 1. Question

Does a composite of six published equity signals (value, cash quality, earnings
surprise, downside risk, momentum, and correlation-aware portfolio construction)
earn a risk-adjusted return over a cap-weighted US large/mid-cap benchmark **after
realistic trading costs**, and how much of it survives liquidity constraints?

Secondary question (the liquidity-risk angle): how much capacity does the strategy
have before market impact erodes the edge, and does accounting for higher
downside correlation in stress reduce drawdowns?

## 2. Universe

- US common stocks listed on NYSE / Nasdaq, US-GAAP filers.
- Each rebalance date: top 1,000 by market cap **as known on that date**.
- Liquidity screen: 60-day median dollar volume ≥ $10M (to be finalised before testing).
- Excluded: ADRs, funds, SPACs, REITs and financials for the cash-quality signal
  (their cash flow and capital concepts differ); treat these exclusions as a choice to
  report, not to tune.

## 3. Data

| Use | Source | Notes |
|---|---|---|
| Historical backtest | WRDS: CRSP (prices, delisting returns), Compustat (fundamentals), I/B/E/S (estimates) | Academic licence: publish code and results only, never raw data. Access ends at graduation. |
| Live / paper trading | SEC EDGAR XBRL `companyfacts` (fundamentals), Alpaca (prices, execution) | Free and redistributable; `filed` date gives point-in-time availability. |

Point-in-time rule: a fundamental value is usable on date *t* only if its filing
date is ≤ *t* − 1 trading day.

## 4. Signals (definitions fixed before testing)

All signals are ranked within Fama-French 12 industry (from SEC SIC codes),
converted to normal scores Φ⁻¹((rank − 0.5)/n), and clipped at ±3. Industries
with fewer than 5 scored names are pooled.

1. **Value**: earnings yield = TTM net income / market cap (higher is better).
   Alternative recorded but not optimised: TTM operating cash flow / EV.
2. **Cash quality**: (TTM operating cash flow − TTM capex) / (total assets − current liabilities).
   A CROCI proxy; Sloan (1996) accruals as robustness check.
3. **Earnings surprise**: standardised unexpected earnings (SUE) from I/B/E/S in the
   backtest. Free live proxy: 2-day abnormal return (close before the event day to
   close after it, minus an equal-weighted universe index) around the latest earnings
   release, dated by the 8-K Item 2.02 filing (after-16:00 ET acceptance moves the
   event to the next trading day); falls back to the latest 10-Q/10-K if no 8-K.
   Releases older than 100 days are treated as missing.
4. **Downside risk**: negative of 3-year downside deviation of monthly returns
   (Sortino-style; lower downside deviation is better).
5. **Momentum**: 12-1 month total return (skip most recent month).
6. **Portfolio fit**: applied at construction, not as a score (see §5).

Composite weights (fixed a priori, informed by the video and literature, not by
this backtest): value 0.20, cash quality 0.20, surprise 0.15, downside risk 0.15,
momentum 0.30. Weights are renormalised over available signals; a company needs at
least 3 of 5. Cash quality is not computed for Finance (FF12 "Money").

## 5. Portfolio construction

- Rank by composite; candidate list = top 200.
- Select 30 names greedily down the ranking, skipping a name if, against the
  names already selected (3-year monthly total returns, ≥24 months of overlap),
  its correlation with any one exceeds 0.80 (near-duplicates) or its average
  correlation exceeds 0.50. Names without enough history are skipped.
- Buffer: current holdings still ranked in the top 45 are considered first (same
  correlation rules), then the remaining slots are filled from the top of the
  ranking. A holding is sold only once it falls below rank 45.
- Variants (all reported, none cherry-picked):
  - A. Equal weight, annual rebalance (the video's method)
  - B. Equal weight, monthly rebalance
  - C. B + position cap at x% of 20-day ADV (capacity test)
  - D. B + correlations estimated on down-market months only
  - Turnover controls, each on B, chosen on the 2000–2014 development period
    net of costs (at most one carried into the holdout run):
    - E. Surprise score decays linearly to zero over 100 days instead of
      dropping out at 100 days
    - F. Each signal's z-score averaged over the last 3 month-ends before the
      composite is formed
    - G. Wider buffer: keep a holding while ranked ≤ 60 instead of ≤ 45

## 6. Evaluation

- Period: as long as data allows (target 2000–present); 2000–2014 for development,
  2015–present held out and run **once**.
- Costs: half-spread + square-root market-impact model; report gross and net.
  Main result: 5 bps half-spread. Cost check: the same portfolios re-costed at 10 and
  20 bps, reported next to the main result; not extra trials, never used to choose.
- Metrics: annualised excess return vs benchmark, Sharpe, Sortino, max drawdown,
  turnover, Fama-French 5-factor + momentum alpha with Newey-West t-stats.
- Multiple testing: report every variant tried; use the Deflated Sharpe Ratio
  (Bailey & López de Prado, 2014).
- Paper trading (Alpaca): evaluated on **tracking error vs the backtest's
  simulated fills over the same dates**, not on P&L. It tests implementation, not
  the edge.

## 7. What would make me conclude "no edge"

Net-of-cost alpha t-stat < 2 on the held-out period, or Deflated Sharpe
probability < 0.95. This is a valid, publishable result.

## Changelog

- 2026-12-20: initial draft.
- 2026-12-20 (before any results): sectors changed from "GICS-style" to FF12, because
  GICS is proprietary and SEC provides SIC. Live surprise proxy dated by 8-K Item 2.02
  instead of the 10-Q filing, which can lag the announcement by weeks; window set to
  2 days. Rank-to-normal scoring replaces z-score + winsorising (same intent, robust
  to outliers by construction). Missing-signal rule (≥3 of 5, renormalised) added.
- 2026-12-20 (before any results): correlation thresholds fixed at 0.80 pairwise /
  0.50 average. A pairwise cap was added alongside the average because an average
  over many names can hide a near-duplicate. Variant C uses 5% of 20-day median
  dollar volume; excess weight is redistributed, then held as cash. Variant D needs
  ≥8 down months (months where the candidates' equal-weighted return was negative).
- 2026-12-20: holdout confirmed as 2015 onward. EDGAR + Alpaca data (2016+, and
  survivorship-biased) lies entirely inside it, so it is used only for diagnostics-only
  backtests (no returns shown, no trial logged) and live paper trading. All
  performance work waits for CRSP/Compustat: develop on 2000–2014, run 2015+ once.
- 2026-12-20 (before any WRDS data was downloaded): WRDS definitions fixed.
  - SUE = (I/B/E/S unadjusted actual quarterly EPS − median forecast from the last
    summary before the announcement, ≤90 days old, restated across splits with CRSP's
    cfacpr) / CRSP close on the trading day before the announcement. Known from the
    announcement date, or the next day if at/after 16:00 ET or at an unknown time;
    older than 100 days = missing (as for the live proxy). Links with WRDS score ≤ 2.
  - Universe: CRSP share codes 10/11 on exchange codes 1–3, excluding SIC 6770 (blank
    checks). Share code 10/11 also excludes ADRs, funds and REITs (code 18), which the
    EDGAR universe includes; recorded as a known difference. Company market cap = sum
    over its share classes (permco); the most liquid class is the trading line.
  - Delisting: CRSP delisting returns compounded into the final day; missing returns
    for codes 500 and 520–584 set to −30% (Shumway 1997), others to 0.
  - Fundamentals: Compustat fundq (INDL/STD/D/C); available from the first 10-Q/10-K
    filing date in comp.co_filedate, else quarter end + 90 days. TTM = sum of the last
    four known, consecutive quarters; YTD cash-flow items differenced to quarters.
    Same 300-day staleness limit as EDGAR. CRSP–Compustat link: CCM, link types LC/LU,
    primary links preferred. SIC from CRSP's name history (point in time).
  - CRSP's legacy format, used here, ends in December 2024, so the one-shot holdout
    run covers 2015–2024.
- 2026-12-21 (before any returns were seen): hold-rank buffer added (keep a holding
  while ranked ≤ 45, fill the rest from the top). Reason: the diagnostics-only EDGAR
  backtest (2019-02 to 2026-11, monthly) showed 480% one-way annual turnover and
  164 bps/yr modelled cost drag at $10M, i.e. names churning around the rank-30
  cutoff. 45 (1.5× the holding count) was fixed from that diagnostic alone, not
  tuned on returns. The no-buffer rule stays available (hold_rank=None) and is
  reported as a variant.
- 2026-12-21 (before any returns were seen): turnover variants E–G registered.
  Diagnostics-only attribution on EDGAR data (2019-01 to 2026-11, 94 month-on-month
  changes, scripts/turnover_attribution.py) put 86% of the score drop in sold names
  on surprise (45%) and momentum (41%); month-on-month rank correlation 0.65 for
  surprise and 0.89 for momentum vs 0.96–0.99 for the other three. Signal weights
  are not changed. E–G are tested on 2000–2014 WRDS data net of costs; every one
  tried counts as a trial in the Deflated Sharpe Ratio.
- 2026-12-21 (before any returns were seen): E–G implementation details. E multiplies
  the surprise z-score by max(0, 1 − age/100), age in days from the event's first
  reaction day to the date data is known; the surprise still counts as available
  (weight renormalisation unchanged). F averages each z-score over the months where it
  was available among this and the previous two month-ends, then forms the composite.
  Flags: run_backtest.py --surprise-decay (E), --smooth 3 (F), --hold-rank 60 (G).
- 2026-12-29 (WRDS data downloaded, before any returns were seen): a 10-Q/10-K filing
  date less than 10 days after the quarter end (186 of 746,730 firm-quarters) is
  treated as a data error and replaced by the 90-day fallback, to avoid look-ahead.
  Loading skips companies none of whose share classes traded $10M on at least 20 days:
  they can't pass the universe's $10M median-volume screen, so results don't change.
- 2026-12-29 (first 2000–2014 run in progress, no returns seen yet): cost check at 10
  and 20 bps half-spread added. The flat 5 bps is too low for the early years: US
  stocks finished moving from fractions to penny ticks only in 2001. The 5 bps main
  result stays as fixed in advance, so early-period net returns are flattered.
- 2026-12-29 (after seeing the default strategy B on 2000–2014, before any other
  variant): remaining details fixed. Variant C uses a $1B fund for both the position
  cap and the impact costs (at $10M the cap never binds). Variant A's first signal is
  1999-12-31, so it trades from January 2000. The no-buffer rule is run as a variant.
  All are run by scripts/run_variants.py and all are reported.
