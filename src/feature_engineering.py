"""Feature engineering for Hull Tactical Market Prediction"""
import pandas as pd
import numpy as np
from typing import List, Dict
import config


class FeatureEngineer:
    # Create advanced features for market prediction# 

    def __init__(self, lookback_window: int = 20):
        self.lookback_window = lookback_window

    def create_all_features(self, df: pd.DataFrame) -> pd.DataFrame:
        # Create all engineered features# 
        df = df.copy()

        print("Creating lagged features...")
        df = self._create_lagged_features(df)

        print("Creating rolling features...")
        df = self._create_rolling_features(df)

        print("Creating interaction features...")
        df = self._create_interaction_features(df)

        print("Creating regime features...")
        df = self._create_regime_features(df)

        print("Creating volatility features...")
        df = self._create_volatility_features(df)

        return df

    def _create_lagged_features(self, df: pd.DataFrame, lags: List[int] = [1, 2, 3, 5, 10]) -> pd.DataFrame:
        # Create lagged versions of key features# 
        # Lag the target (simulating what we'd have in production)
        if 'market_forward_excess_returns' in df.columns:
            for lag in lags:
                df[f'excess_returns_lag_{lag}'] = df['market_forward_excess_returns'].shift(lag)

        # Lag volatility features (important for regime detection)
        vol_features = config.FEATURE_GROUPS['volatility']
        for feature in vol_features:
            if feature in df.columns:
                for lag in [1, 3, 5]:
                    df[f'{feature}_lag_{lag}'] = df[feature].shift(lag)

        return df

    def _create_rolling_features(self, df: pd.DataFrame) -> pd.DataFrame:
        # Create rolling statistics# 
        windows = [5, 10, 20, 60]

        # Rolling features for excess returns (if available)
        if 'market_forward_excess_returns' in df.columns:
            for window in windows:
                df[f'excess_returns_ma_{window}'] = df['market_forward_excess_returns'].rolling(window).mean()
                df[f'excess_returns_std_{window}'] = df['market_forward_excess_returns'].rolling(window).std()
                df[f'excess_returns_sharpe_{window}'] = (
                    df[f'excess_returns_ma_{window}'] / df[f'excess_returns_std_{window}']
                )

        # Rolling features for market indicators
        market_features = config.FEATURE_GROUPS['market'][:3]  # Use first 3 to avoid too many features
        for feature in market_features:
            if feature in df.columns:
                for window in [10, 20]:
                    df[f'{feature}_ma_{window}'] = df[feature].rolling(window).mean()
                    df[f'{feature}_std_{window}'] = df[feature].rolling(window).std()

        return df

    def _create_interaction_features(self, df: pd.DataFrame) -> pd.DataFrame:
        # Create interaction features between important groups# 
        # Volatility × Sentiment interactions (fear gauge)
        if 'V1' in df.columns and 'S1' in df.columns:
            df['vol_sent_interaction'] = df['V1'] * df['S1']

        # Interest rate × Market interactions (monetary policy impact)
        if 'I1' in df.columns and 'M1' in df.columns:
            df['rate_market_interaction'] = df['I1'] * df['M1']

        # Price/Valuation × Economic interactions (fundamental strength)
        if 'P1' in df.columns and 'E1' in df.columns:
            df['valuation_econ_interaction'] = df['P1'] * df['E1']

        return df

    def _create_regime_features(self, df: pd.DataFrame) -> pd.DataFrame:
        # Create regime detection features using binary indicators# 
        binary_features = config.FEATURE_GROUPS['binary']

        # Count active regime signals
        df['regime_signal_count'] = df[binary_features].sum(axis=1)

        # Regime stability (how often regime changes)
        if 'D1' in df.columns:
            df['regime_changes'] = (df['D1'] != df['D1'].shift(1)).astype(int).rolling(20).sum()

        # Create composite regime indicator
        # Positive regime: more positive signals than negative
        positive_signals = (df[binary_features] == 1).sum(axis=1)
        negative_signals = (df[binary_features] == -1).sum(axis=1)
        df['regime_composite'] = positive_signals - negative_signals

        return df

    def _create_volatility_features(self, df: pd.DataFrame) -> pd.DataFrame:
        # Create volatility-specific features for risk management# 
        vol_features = config.FEATURE_GROUPS['volatility']

        # Average volatility across all indicators
        available_vol_features = [f for f in vol_features if f in df.columns]
        if available_vol_features:
            df['avg_volatility'] = df[available_vol_features].mean(axis=1)
            df['max_volatility'] = df[available_vol_features].max(axis=1)
            df['min_volatility'] = df[available_vol_features].min(axis=1)
            df['vol_spread'] = df['max_volatility'] - df['min_volatility']

        # Volatility regime (high/low)
        if 'avg_volatility' in df.columns:
            vol_median = df['avg_volatility'].median()
            df['high_vol_regime'] = (df['avg_volatility'] > vol_median).astype(int)

        # Volatility trend
        if 'V1' in df.columns:
            df['vol_trend'] = df['V1'] - df['V1'].rolling(20).mean()

        return df

    def get_feature_importance_groups(self, df: pd.DataFrame) -> Dict[str, List[str]]:
        # Group features by type for model analysis# 
        engineered_features = {
            'lagged': [col for col in df.columns if 'lag_' in col],
            'rolling': [col for col in df.columns if '_ma_' in col or '_std_' in col or '_sharpe_' in col],
            'interaction': [col for col in df.columns if '_interaction' in col],
            'regime': [col for col in df.columns if 'regime' in col],
            'volatility_derived': [col for col in df.columns if col.startswith('avg_volatility') or
                                   col.startswith('max_volatility') or col.startswith('min_volatility') or
                                   col in ['vol_spread', 'high_vol_regime', 'vol_trend']],
        }
        return engineered_features


class VolatilityManager:
    # Manage volatility constraints for allocation# 

    def __init__(self, constraint: float = config.VOLATILITY_CONSTRAINT):
        self.constraint = constraint
        self.market_vol_history = []

    def calculate_realized_volatility(self, returns: pd.Series, window: int = 20) -> float:
        # Calculate realized volatility from returns# 
        return returns.rolling(window).std().iloc[-1]

    def adjust_allocation_for_volatility(
        self,
        base_allocation: float,
        predicted_vol: float,
        market_vol: float
    ) -> float:
        """Adjust allocation to respect volatility constraint"""
        max_allowed = self.constraint

        # Scale down if we predict volatility will be higher than usual
        if predicted_vol > market_vol * 1.2:  # 20% higher than current
            vol_scalar = market_vol / predicted_vol
            adjusted = base_allocation * vol_scalar
        else:
            adjusted = base_allocation

        # Ensure within bounds
        final_allocation = np.clip(adjusted, config.MIN_ALLOCATION, min(max_allowed, config.MAX_ALLOCATION))

        return final_allocation

    def estimate_portfolio_volatility(self, allocation: float, market_vol: float) -> float:
        # Estimate portfolio volatility given allocation# 
        """Estimate portfolio volatility given allocation"""
