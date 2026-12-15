"""Performance metrics and analysis tools."""

import pandas as pd
import numpy as np
from typing import Dict


class PerformanceMetrics:
    """Calculate various performance metrics for trading strategies."""

    @staticmethod
    def sharpe_ratio(
        returns: pd.Series, risk_free_rate: float = 0.0, periods: int = 252
    ) -> float:
        """Calculate annualized Sharpe ratio.

        Args:
            returns: Series of period returns
            risk_free_rate: Annual risk-free rate
            periods: Number of periods per year (252 for daily)

        Returns:
            Sharpe ratio
        """
        excess_returns = returns - risk_free_rate / periods
        if float(excess_returns.std()) == 0:
            return 0.0
        return float(np.sqrt(periods) * excess_returns.mean() / excess_returns.std())

    @staticmethod
    def sortino_ratio(
        returns: pd.Series, risk_free_rate: float = 0.0, periods: int = 252
    ) -> float:
        """Calculate Sortino ratio (Sharpe using only downside volatility).

        Args:
            returns: Series of period returns
            risk_free_rate: Annual risk-free rate
            periods: Number of periods per year

        Returns:
            Sortino ratio
        """
        excess_returns = returns - risk_free_rate / periods
        downside_returns = excess_returns[excess_returns < 0]
        if len(downside_returns) == 0 or float(downside_returns.std()) == 0:
            return 0.0
        downside_std = float(downside_returns.std())
        return float(np.sqrt(periods) * excess_returns.mean() / downside_std)

    @staticmethod
    def max_drawdown(equity: pd.Series) -> float:
        """Calculate maximum drawdown.

        Args:
            equity: Series of equity values

        Returns:
            Maximum drawdown as negative fraction
        """
        cummax = equity.cummax()
        drawdown = (equity - cummax) / cummax
        return float(drawdown.min())

    @staticmethod
    def calmar_ratio(returns: pd.Series, periods: int = 252) -> float:
        """Calculate Calmar ratio (CAGR / max drawdown).

        Args:
            returns: Series of period returns
            periods: Number of periods per year

        Returns:
            Calmar ratio
        """
        # Calculate CAGR
        total_return = float(np.prod(1 + returns)) - 1
        n_years = len(returns) / periods
        cagr = (1 + total_return) ** (1 / n_years) - 1 if n_years > 0 else 0.0

        # Calculate max drawdown from cumulative returns
        cum_returns = (1 + returns).cumprod()
        max_dd = float(PerformanceMetrics.max_drawdown(cum_returns))

        if max_dd == 0:
            return 0.0
        return float(cagr / abs(max_dd))

    @staticmethod
    def win_rate(returns: pd.Series) -> float:
        """Calculate win rate (fraction of positive returns).

        Args:
            returns: Series of period returns

        Returns:
            Win rate in [0, 1]
        """
        non_zero = returns[returns != 0]
        if len(non_zero) == 0:
            return 0.0
        return float((non_zero > 0).sum() / len(non_zero))

    @staticmethod
    def profit_factor(returns: pd.Series) -> float:
        """Calculate profit factor (sum wins / sum losses).

        Args:
            returns: Series of period returns

        Returns:
            Profit factor
        """
        wins = float(returns[returns > 0].sum())
        losses = float(abs(returns[returns < 0].sum()))
        if losses == 0:
            return np.inf if wins > 0 else 0.0
        return float(wins / losses)

    @staticmethod
    def alpha_beta(
        returns: pd.Series, market: pd.Series, periods: int = 252
    ) -> Dict[str, float]:
        """Beta-adjusted alpha: OLS of ``returns = a + beta * market + e``.

        A book that just holds more market risk than its benchmark (beta > 1)
        beats it in rising markets without any selection skill; its excess
        return and information ratio reward that. Alpha is the intercept: the
        return left after removing ``beta`` times the market's.

        Args:
            returns: Period returns of the book.
            market: Period returns of the benchmark, aligned by index.
            periods: Periods per year, to annualize.

        Returns:
            Dict with ``alpha`` (annualized intercept, ``a * periods``),
            ``beta``, ``alpha_tstat`` (intercept over its OLS standard error),
            ``residual_volatility`` (annualized) and ``appraisal_ratio``
            (alpha over residual volatility: a beta-adjusted information
            ratio, roughly ``alpha_tstat / sqrt(years)``). All NaN with
            fewer than 3 aligned periods or a constant market.
        """
        df = pd.concat([returns, market], axis=1, join="inner").dropna()
        nan = float("nan")
        out = {
            "alpha": nan,
            "beta": nan,
            "alpha_tstat": nan,
            "residual_volatility": nan,
            "appraisal_ratio": nan,
        }
        n = len(df)
        if n < 3:
            return out
        y = df.iloc[:, 0].to_numpy(dtype=float)
        x = df.iloc[:, 1].to_numpy(dtype=float)
        x_mean = x.mean()
        sxx = float(((x - x_mean) ** 2).sum())
        if sxx == 0:
            return out

        beta = float(((x - x_mean) * (y - y.mean())).sum() / sxx)
        a = float(y.mean() - beta * x_mean)
        resid = y - a - beta * x
        s2 = float((resid**2).sum() / (n - 2))
        se_a = np.sqrt(s2 * (1.0 / n + x_mean**2 / sxx))

        out["alpha"] = a * periods
        out["beta"] = beta
        out["residual_volatility"] = float(np.sqrt(s2 * periods))
        if s2 > 1e-12 * float(y.var()):  # else an exact fit: t-stat undefined
            out["alpha_tstat"] = float(a / se_a)
            out["appraisal_ratio"] = float(a / np.sqrt(s2) * np.sqrt(periods))
        return out

    @staticmethod
    def calculate_all(
        returns: pd.Series, equity: pd.Series, periods: int = 252
    ) -> Dict[str, float]:
        """Calculate comprehensive set of metrics.

        Args:
            returns: Series of period returns
            equity: Series of equity values
            periods: Number of periods per year

        Returns:
            Dictionary of all metrics
        """
        return {
            "sharpe_ratio": PerformanceMetrics.sharpe_ratio(returns, periods=periods),
            "sortino_ratio": PerformanceMetrics.sortino_ratio(returns, periods=periods),
            "calmar_ratio": PerformanceMetrics.calmar_ratio(returns, periods=periods),
            "max_drawdown": PerformanceMetrics.max_drawdown(equity),
            "win_rate": PerformanceMetrics.win_rate(returns),
            "profit_factor": PerformanceMetrics.profit_factor(returns),
            "total_return": float((equity.iloc[-1] / equity.iloc[0]) - 1),
            "volatility": float(returns.std() * np.sqrt(periods)),
        }
