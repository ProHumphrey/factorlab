"""Performance metrics, factor alpha with Newey-West errors, Deflated Sharpe Ratio."""

from __future__ import annotations

import math
from dataclasses import dataclass
from statistics import NormalDist

import numpy as np
import pandas as pd

TRADING_DAYS = 252
_N = NormalDist()
EULER_GAMMA = 0.5772156649015329


# --- summary statistics -----------------------------------------------------

def to_monthly(daily_returns: pd.Series) -> pd.Series:
    return (1 + daily_returns).resample("ME").prod() - 1


def max_drawdown(returns: pd.Series) -> float:
    nav = (1 + returns).cumprod()
    return float((nav / nav.cummax() - 1).min())


def summary(
    daily: pd.Series,
    benchmark: pd.Series | None = None,
    rf_daily: pd.Series | None = None,
    turnover: pd.Series | None = None,
) -> dict[str, float]:
    """Annualised statistics from daily returns. rf_daily defaults to 0."""
    r = daily.dropna()
    rf = rf_daily.reindex(r.index).fillna(0.0) if rf_daily is not None else 0.0
    ex = r - rf
    years = len(r) / TRADING_DAYS
    downside = np.sqrt(np.mean(np.minimum(ex, 0.0) ** 2)) * math.sqrt(TRADING_DAYS)
    out = {
        "years": years,
        "cagr": float((1 + r).prod() ** (1 / years) - 1) if years > 0 else float("nan"),
        "vol": float(r.std() * math.sqrt(TRADING_DAYS)),
        "sharpe": float(ex.mean() / ex.std() * math.sqrt(TRADING_DAYS)) if ex.std() > 0 else float("nan"),
        "sortino": float(ex.mean() * TRADING_DAYS / downside) if downside > 0 else float("nan"),
        "max_drawdown": max_drawdown(r),
    }
    if benchmark is not None:
        b = benchmark.reindex(r.index).fillna(0.0)
        active = r - b
        te = active.std() * math.sqrt(TRADING_DAYS)
        out["benchmark_cagr"] = float((1 + b).prod() ** (1 / years) - 1)
        out["excess_return"] = float(active.mean() * TRADING_DAYS)
        out["tracking_error"] = float(te)
        out["information_ratio"] = float(active.mean() * TRADING_DAYS / te) if te > 0 else float("nan")
    if turnover is not None:
        out["annual_turnover"] = float(turnover.reindex(r.index).fillna(0).sum() / years)
    return out


# --- factor regression with Newey-West standard errors ----------------------

@dataclass
class Regression:
    params: pd.Series
    tstats: pd.Series
    r2: float
    nobs: int
    lags: int


def newey_west_ols(y: pd.Series, X: pd.DataFrame, lags: int | None = None) -> Regression:
    """OLS of y on [const, X] with Newey-West (Bartlett) HAC standard errors."""
    data = pd.concat([y.rename("y"), X], axis=1).dropna()
    yv = data["y"].to_numpy()
    Xv = np.column_stack([np.ones(len(data)), data[X.columns].to_numpy()])
    n, k = Xv.shape
    if lags is None:
        lags = int(math.floor(4 * (n / 100) ** (2 / 9)))
    xtx_inv = np.linalg.inv(Xv.T @ Xv)
    beta = xtx_inv @ Xv.T @ yv
    e = yv - Xv @ beta
    xe = Xv * e[:, None]
    S = xe.T @ xe
    for lag in range(1, lags + 1):
        w = 1 - lag / (lags + 1)
        g = xe[lag:].T @ xe[:-lag]
        S += w * (g + g.T)
    cov = xtx_inv @ S @ xtx_inv
    se = np.sqrt(np.diag(cov))
    names = ["alpha"] + list(X.columns)
    r2 = 1 - (e @ e) / np.sum((yv - yv.mean()) ** 2)
    return Regression(pd.Series(beta, names), pd.Series(beta / se, names), float(r2), n, lags)


def factor_alpha(monthly_returns: pd.Series, factors: pd.DataFrame) -> Regression:
    """Regress monthly excess returns on factor returns (e.g. FF5 + momentum).
    factors must include 'RF'; alpha in the result is monthly."""
    joined = pd.concat([monthly_returns.rename("r"), factors], axis=1, join="inner")
    y = joined["r"] - joined["RF"]
    X = joined[[c for c in factors.columns if c != "RF"]]
    return newey_west_ols(y, X)


# --- Deflated Sharpe Ratio (Bailey & López de Prado, 2014) ------------------

def expected_max_sharpe(n_trials: int, sharpe_variance: float) -> float:
    """Expected maximum Sharpe (per period) among n_trials unskilled strategies."""
    if n_trials <= 1:
        return 0.0
    return math.sqrt(sharpe_variance) * (
        (1 - EULER_GAMMA) * _N.inv_cdf(1 - 1 / n_trials)
        + EULER_GAMMA * _N.inv_cdf(1 - 1 / (n_trials * math.e))
    )


def probabilistic_sharpe(returns: pd.Series, benchmark_sharpe: float = 0.0) -> float:
    """P(true per-period Sharpe > benchmark_sharpe), adjusting for skew and kurtosis."""
    r = returns.dropna()
    n = len(r)
    sr = r.mean() / r.std()
    skew = float(r.skew())
    kurt = float(r.kurt()) + 3.0  # pandas gives excess kurtosis
    denom = math.sqrt(max(1 - skew * sr + (kurt - 1) / 4 * sr**2, 1e-12))
    return _N.cdf((sr - benchmark_sharpe) * math.sqrt(n - 1) / denom)


def deflated_sharpe(returns: pd.Series, trial_sharpes: list[float]) -> float:
    """Probability the strategy's Sharpe is real given how many variants were tried.

    trial_sharpes: per-period Sharpe of every variant tried (including this one),
    measured at the same frequency as `returns`.
    """
    n = len(trial_sharpes)
    var = float(np.var(trial_sharpes, ddof=1)) if n > 1 else 0.0
    return probabilistic_sharpe(returns, expected_max_sharpe(n, var))
