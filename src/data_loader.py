"""Data loading and preprocessing utilities"""
import pandas as pd
import numpy as np
from typing import Tuple, Optional, List
import config


class DataLoader:
    # Handle data loading and basic preprocessing# 

    def __init__(self):
        self.train = None
        self.test = None
        self.feature_cols = None

    def load_data(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        # Load training and test datasets# 
        print("Loading data...")
        self.train = pd.read_csv(config.TRAIN_FILE)
        self.test = pd.read_csv(config.TEST_FILE)

        # Identify feature columns (exclude date_id, targets, and test-specific cols)
        exclude_cols = ['date_id'] + config.TARGET_COLS + [
            'is_scored', 'lagged_forward_returns',
            'lagged_risk_free_rate', 'lagged_market_forward_excess_returns'
        ]
        self.feature_cols = [col for col in self.train.columns if col not in exclude_cols]

        print(f"Train shape: {self.train.shape}")
        print(f"Test shape: {self.test.shape}")
        print(f"Features: {len(self.feature_cols)}")

        return self.train, self.test

    def get_feature_stats(self) -> pd.DataFrame:
        # Get comprehensive statistics about features# 
        if self.train is None:
            self.load_data()

        stats = []
        for col in self.feature_cols:
            stat = {
                'feature': col,
                'group': self._get_feature_group(col),
                'dtype': str(self.train[col].dtype),
                'missing_pct': self.train[col].isnull().mean() * 100,
                'unique_values': self.train[col].nunique(),
                'mean': self.train[col].mean() if self.train[col].dtype != 'object' else None,
                'std': self.train[col].std() if self.train[col].dtype != 'object' else None,
                'min': self.train[col].min() if self.train[col].dtype != 'object' else None,
                'max': self.train[col].max() if self.train[col].dtype != 'object' else None,
            }
            stats.append(stat)

        return pd.DataFrame(stats)

    def _get_feature_group(self, col: str) -> str:
        # Identify which group a feature belongs to# 
        for group_name, features in config.FEATURE_GROUPS.items():
            if col in features:
                return group_name
        return 'unknown'

    def get_target_correlation(self) -> pd.DataFrame:
        # Calculate correlation between features and target# 
        if self.train is None:
            self.load_data()

        correlations = []
        target = 'market_forward_excess_returns'

        for col in self.feature_cols:
            if self.train[col].dtype in ['int64', 'float64']:
                corr = self.train[col].corr(self.train[target])
                correlations.append({
                    'feature': col,
                    'group': self._get_feature_group(col),
                    'correlation': corr,
                    'abs_correlation': abs(corr) if not pd.isna(corr) else 0
                })

        df = pd.DataFrame(correlations).sort_values('abs_correlation', ascending=False)
        return df

    def create_time_series_split(self, n_splits: int = 5) -> List[Tuple[np.ndarray, np.ndarray]]:
        # Create time-series cross-validation splits# 
        if self.train is None:
            self.load_data()

        n = len(self.train)
        test_size = n // (n_splits + 1)

        splits = []
        for i in range(n_splits):
            train_end = n - (n_splits - i) * test_size
            test_end = train_end + test_size

            train_idx = np.arange(0, train_end)
            test_idx = np.arange(train_end, test_end)

            splits.append((train_idx, test_idx))

        return splits

    def get_feature_availability_by_date(self) -> pd.DataFrame:
        # Analyze feature availability over time (sparse features)# 
        if self.train is None:
            self.load_data()

        # Group by date ranges to see when features are available
        date_ranges = [
            (0, 1000), (1000, 3000), (3000, 5000),
            (5000, 7000), (7000, 9021)
        ]

        availability = []
        for start, end in date_ranges:
            subset = self.train[(self.train['date_id'] >= start) & (self.train['date_id'] < end)]
            for col in self.feature_cols:
                availability.append({
                    'feature': col,
                    'group': self._get_feature_group(col),
                    'date_range': f'{start}-{end}',
                    'availability_pct': (1 - subset[col].isnull().mean()) * 100
                })

        return pd.DataFrame(availability)


def prepare_features_and_target(
    df: pd.DataFrame,
    feature_cols: List[str],
    target_col: str = 'market_forward_excess_returns',
    handle_missing: str = 'forward_fill'
) -> Tuple[pd.DataFrame, pd.Series]:
    """Prepare features and target for modeling"""
    X = df[feature_cols].copy()
    y = df[target_col].copy()

    # Handle missing values
    if handle_missing == 'forward_fill':
        X = X.fillna(method='ffill').fillna(0)
    elif handle_missing == 'zero':
        X = X.fillna(0)
    elif handle_missing == 'mean':
        X = X.fillna(X.mean())

    return X, y
