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
- Variants (all reported, none cherry-picked):
  - A. Equal weight, annual rebalance (the video's method)
  - B. Equal weight, monthly rebalance
  - C. B + position cap at x% of 20-day ADV (capacity test)
  - D. B + correlations estimated on down-market months only

## 6. Evaluation

- Period: as long as data allows (target 2000–present); 2000–2014 for development,
  2015–present held out and run **once**.
- Costs: half-spread + square-root market-impact model; report gross and net.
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
