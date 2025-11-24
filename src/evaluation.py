"""Evaluation metrics for Hull Tactical Market Prediction"""
import pandas as pd
import numpy as np
from typing import Dict, Tuple


class PerformanceEvaluator:
    """Calculate competition-specific performance metrics"""

    def __init__(self):
        self.results_history = []

    def calculate_sharpe_ratio(
        self,
        returns: pd.Series,
        risk_free_rate: pd.Series = None,
        annualization_factor: float = 252
    ) -> float:
        """Calculate Sharpe Ratio

        Args:
            returns: Series of returns
            risk_free_rate: Series of risk-free rates (if None, assumes already excess returns)
            annualization_factor: 252 for daily, 12 for monthly

        Returns:
            Sharpe ratio
        """
        if risk_free_rate is not None:
            excess_returns = returns - risk_free_rate
        else:
            excess_returns = returns

        if len(excess_returns) == 0 or excess_returns.std() == 0:
            return 0.0

        sharpe = (excess_returns.mean() / excess_returns.std()) * np.sqrt(annualization_factor)
        return sharpe

    def calculate_portfolio_metrics(
        self,
        allocations: pd.Series,
        market_returns: pd.Series,
        risk_free_rate: pd.Series
    ) -> Dict[str, float]:
        """Calculate comprehensive portfolio metrics

        Args:
            allocations: Series of daily allocations (0-2x)
            market_returns: Series of market forward returns
            risk_free_rate: Series of risk-free rates

        Returns:
            Dictionary of metrics
        """
        # Calculate portfolio returns
        # allocation of 0 = all cash (risk-free rate)
        # allocation of 1 = fully invested (market return)
        # allocation of 2 = 2x leveraged
        portfolio_returns = allocations * market_returns + (1 - allocations) * risk_free_rate

        # Market excess returns for comparison
        market_excess_returns = market_returns - risk_free_rate
        portfolio_excess_returns = portfolio_returns - risk_free_rate

        # Calculate metrics
        metrics = {
            # Returns
            'total_return': portfolio_returns.sum(),
            'annualized_return': portfolio_returns.mean() * 252,
            'market_total_return': market_returns.sum(),
            'excess_return': portfolio_excess_returns.sum() - market_excess_returns.sum(),

            # Risk
            'volatility': portfolio_returns.std() * np.sqrt(252),
            'market_volatility': market_returns.std() * np.sqrt(252),
            'volatility_ratio': (portfolio_returns.std() / market_returns.std()) if market_returns.std() > 0 else 0,

            # Risk-adjusted
            'sharpe_ratio': self.calculate_sharpe_ratio(portfolio_returns, risk_free_rate),
            'market_sharpe_ratio': self.calculate_sharpe_ratio(market_returns, risk_free_rate),

            # Drawdown
            'max_drawdown': self._calculate_max_drawdown(portfolio_returns),
            'market_max_drawdown': self._calculate_max_drawdown(market_returns),

            # Win rate
            'win_rate': (portfolio_excess_returns > 0).mean(),
            'market_win_rate': (market_excess_returns > 0).mean(),

            # Allocation stats
            'avg_allocation': allocations.mean(),
            'max_allocation': allocations.max(),
            'min_allocation': allocations.min(),
        }

        # Calculate information ratio (excess return vs market per unit of tracking error)
        tracking_error = (portfolio_returns - market_returns).std() * np.sqrt(252)
        if tracking_error > 0:
            metrics['information_ratio'] = (metrics['annualized_return'] - metrics['market_total_return'] * 252) / tracking_error
        else:
            metrics['information_ratio'] = 0.0

        return metrics

    def _calculate_max_drawdown(self, returns: pd.Series) -> float:
        """Calculate maximum drawdown"""
        cumulative = (1 + returns).cumprod()
        running_max = cumulative.expanding().max()
        drawdown = (cumulative - running_max) / running_max
        return drawdown.min()

    def check_volatility_constraint(
        self,
        allocations: pd.Series,
        market_returns: pd.Series,
        risk_free_rate: pd.Series,
        constraint: float = 1.20
    ) -> Tuple[bool, float]:
        """Check if volatility constraint is satisfied

        Args:
            allocations: Series of allocations
            market_returns: Market returns
            risk_free_rate: Risk-free rates
            constraint: Maximum allowed volatility ratio (default 1.20 = 120%)

        Returns:
            (constraint_satisfied, actual_ratio)
        """
        portfolio_returns = allocations * market_returns + (1 - allocations) * risk_free_rate
        portfolio_vol = portfolio_returns.std()
        market_vol = market_returns.std()

        if market_vol == 0:
            return True, 0.0

        vol_ratio = portfolio_vol / market_vol
        constraint_satisfied = vol_ratio <= constraint

        return constraint_satisfied, vol_ratio

    def evaluate_predictions(
        self,
        y_true: pd.Series,
        y_pred: pd.Series
    ) -> Dict[str, float]:
        """Evaluate return predictions

        Args:
            y_true: True excess returns
            y_pred: Predicted excess returns

        Returns:
            Dictionary of prediction metrics
        """
        from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

        metrics = {
            'mse': mean_squared_error(y_true, y_pred),
            'rmse': np.sqrt(mean_squared_error(y_true, y_pred)),
            'mae': mean_absolute_error(y_true, y_pred),
            'r2': r2_score(y_true, y_pred),
            'directional_accuracy': ((y_true > 0) == (y_pred > 0)).mean(),
        }

        # Correlation
        if isinstance(y_pred, np.ndarray):
            y_pred_series = pd.Series(y_pred, index=y_true.index)
        else:
            y_pred_series = y_pred
        metrics['correlation'] = y_true.corr(y_pred_series)

        return metrics

    def print_metrics(self, metrics: Dict[str, float]):
        """Pretty print metrics"""
        print("\n" + "="*60)
        print("PERFORMANCE METRICS")
        print("="*60)

        print("\nReturns:")
        print(f"  Portfolio Annualized Return: {metrics['annualized_return']*100:.2f}%")
        print(f"  Market Annualized Return: {metrics.get('market_total_return', 0)*252*100:.2f}%")
        print(f"  Excess Return: {metrics.get('excess_return', 0)*100:.2f}%")

        print("\nRisk:")
        print(f"  Portfolio Volatility: {metrics['volatility']*100:.2f}%")
        print(f"  Market Volatility: {metrics['market_volatility']*100:.2f}%")
        print(f"  Volatility Ratio: {metrics['volatility_ratio']:.2f}x")

        print("\nRisk-Adjusted Performance:")
        print(f"  Portfolio Sharpe Ratio: {metrics['sharpe_ratio']:.3f}")
        print(f"  Market Sharpe Ratio: {metrics['market_sharpe_ratio']:.3f}")
        print(f"  Information Ratio: {metrics.get('information_ratio', 0):.3f}")

        print("\nDrawdown:")
        print(f"  Max Drawdown: {metrics['max_drawdown']*100:.2f}%")
        print(f"  Market Max Drawdown: {metrics['market_max_drawdown']*100:.2f}%")

        print("\nAllocation:")
        print(f"  Average Allocation: {metrics['avg_allocation']:.2f}x")
        print(f"  Max Allocation: {metrics['max_allocation']:.2f}x")
        print(f"  Min Allocation: {metrics['min_allocation']:.2f}x")

        print("\n" + "="*60)


class AllocationStrategy:
    """Convert return predictions to allocation decisions"""

    def __init__(
        self,
        min_allocation: float = 0.0,
        max_allocation: float = 2.0,
        volatility_constraint: float = 1.20
    ):
        self.min_allocation = min_allocation
        self.max_allocation = max_allocation
        self.volatility_constraint = volatility_constraint

    def simple_threshold_allocation(
        self,
        predicted_returns: pd.Series,
        threshold: float = 0.0
    ) -> pd.Series:
        """Simple allocation: full if positive prediction, cash if negative

        Args:
            predicted_returns: Predicted excess returns
            threshold: Minimum return to allocate

        Returns:
            Series of allocations
        """
        allocations = pd.Series(index=predicted_returns.index, dtype=float)
        allocations[predicted_returns > threshold] = 1.0
        allocations[predicted_returns <= threshold] = 0.0

        return allocations

    def proportional_allocation(
        self,
        predicted_returns: pd.Series,
        scale_factor: float = 100.0
    ) -> pd.Series:
        """Proportional to predicted return magnitude

        Args:
            predicted_returns: Predicted excess returns
            scale_factor: Scaling to convert returns to allocation

        Returns:
            Series of allocations
        """
        # Scale predictions to allocation range
        allocations = predicted_returns * scale_factor

        # Clip to valid range
        allocations = allocations.clip(self.min_allocation, self.max_allocation)

        return allocations

    def kelly_criterion_allocation(
        self,
        predicted_returns: pd.Series,
        predicted_volatility: pd.Series,
        risk_aversion: float = 0.5
    ) -> pd.Series:
        """Kelly criterion with risk aversion

        f = (expected_return / variance) * risk_aversion

        Args:
            predicted_returns: Expected returns
            predicted_volatility: Expected volatility
            risk_aversion: Risk aversion parameter (0-1, default 0.5 = half Kelly)

        Returns:
            Series of allocations
        """
        # Avoid division by zero
        variance = predicted_volatility ** 2
        variance = variance.replace(0, 1e-6)

        # Kelly fraction
        kelly_fraction = (predicted_returns / variance) * risk_aversion

        # Clip to valid range
        allocations = kelly_fraction.clip(self.min_allocation, self.max_allocation)

        return allocations

    def regime_based_allocation(
        self,
        predicted_returns: pd.Series,
        regime_indicator: pd.Series
    ) -> pd.Series:
        """Adjust allocation based on market regime

        Args:
            predicted_returns: Predicted returns
            regime_indicator: Regime signal (-1, 0, 1)

        Returns:
            Series of allocations
        """
        allocations = pd.Series(index=predicted_returns.index, dtype=float)

        # Positive regime + positive prediction = higher allocation
        mask_bullish = (predicted_returns > 0) & (regime_indicator > 0)
        allocations[mask_bullish] = self.max_allocation

        # Positive prediction but uncertain regime = moderate allocation
        mask_neutral_positive = (predicted_returns > 0) & (regime_indicator == 0)
        allocations[mask_neutral_positive] = 1.0

        # Negative regime or negative prediction = cash
        mask_bearish = (predicted_returns <= 0) | (regime_indicator < 0)
        allocations[mask_bearish] = self.min_allocation

        return allocations
