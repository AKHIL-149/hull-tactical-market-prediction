"""Model implementations for Hull Tactical Market Prediction"""
import pandas as pd
import numpy as np
from typing import Dict, Any, Tuple
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge, Lasso
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')


class BaseModel:
    """Base class for all models"""

    def __init__(self, name: str = "BaseModel"):
        self.name = name
        self.model = None
        self.scaler = StandardScaler()
        self.is_fitted = False
        self.feature_names = None

    def fit(self, X: pd.DataFrame, y: pd.Series):
        """Fit the model"""
        raise NotImplementedError

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Make predictions"""
        raise NotImplementedError

    def get_feature_importance(self) -> pd.DataFrame:
        """Get feature importance if available"""
        return None


class LinearModel(BaseModel):
    """Linear regression with regularization"""

    def __init__(self, alpha: float = 1.0, use_lasso: bool = False):
        super().__init__(name=f"{'Lasso' if use_lasso else 'Ridge'}_alpha{alpha}")
        self.alpha = alpha
        self.model = Lasso(alpha=alpha) if use_lasso else Ridge(alpha=alpha)

    def fit(self, X: pd.DataFrame, y: pd.Series):
        """Fit linear model"""
        self.feature_names = X.columns.tolist()

        # Handle missing values
        X_clean = X.fillna(0)

        # Scale features
        X_scaled = self.scaler.fit_transform(X_clean)

        # Fit model
        self.model.fit(X_scaled, y)
        self.is_fitted = True

        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predict with linear model"""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")

        X_clean = X.fillna(0)
        X_scaled = self.scaler.transform(X_clean)

        return self.model.predict(X_scaled)

    def get_feature_importance(self) -> pd.DataFrame:
        """Get feature coefficients"""
        if not self.is_fitted:
            return None

        importance_df = pd.DataFrame({
            'feature': self.feature_names,
            'coefficient': self.model.coef_,
            'abs_coefficient': np.abs(self.model.coef_)
        }).sort_values('abs_coefficient', ascending=False)

        return importance_df


class RandomForestModel(BaseModel):
    """Random Forest Regressor"""

    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: int = 10,
        min_samples_split: int = 10,
        random_state: int = 42
    ):
        super().__init__(name=f"RandomForest_n{n_estimators}_d{max_depth}")
        self.model = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            random_state=random_state,
            n_jobs=-1
        )

    def fit(self, X: pd.DataFrame, y: pd.Series):
        """Fit random forest"""
        self.feature_names = X.columns.tolist()
        X_clean = X.fillna(0)

        self.model.fit(X_clean, y)
        self.is_fitted = True

        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predict with random forest"""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")

        X_clean = X.fillna(0)
        return self.model.predict(X_clean)

    def get_feature_importance(self) -> pd.DataFrame:
        """Get feature importance from random forest"""
        if not self.is_fitted:
            return None

        importance_df = pd.DataFrame({
            'feature': self.feature_names,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False)

        return importance_df


class GradientBoostingModel(BaseModel):
    """Gradient Boosting Regressor"""

    def __init__(
        self,
        n_estimators: int = 100,
        learning_rate: float = 0.1,
        max_depth: int = 5,
        random_state: int = 42
    ):
        super().__init__(name=f"GBM_n{n_estimators}_lr{learning_rate}_d{max_depth}")
        self.model = GradientBoostingRegressor(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            max_depth=max_depth,
            random_state=random_state
        )

    def fit(self, X: pd.DataFrame, y: pd.Series):
        """Fit gradient boosting model"""
        self.feature_names = X.columns.tolist()
        X_clean = X.fillna(0)

        self.model.fit(X_clean, y)
        self.is_fitted = True

        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predict with gradient boosting"""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")

        X_clean = X.fillna(0)
        return self.model.predict(X_clean)

    def get_feature_importance(self) -> pd.DataFrame:
        """Get feature importance"""
        if not self.is_fitted:
            return None

        importance_df = pd.DataFrame({
            'feature': self.feature_names,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False)

        return importance_df


class EnsembleModel(BaseModel):
    """Ensemble of multiple models"""

    def __init__(self, models: list, weights: list = None):
        super().__init__(name="Ensemble")
        self.models = models
        self.weights = weights if weights else [1.0/len(models)] * len(models)

        # Normalize weights
        total = sum(self.weights)
        self.weights = [w/total for w in self.weights]

    def fit(self, X: pd.DataFrame, y: pd.Series):
        """Fit all models in ensemble"""
        for model in self.models:
            print(f"  Training {model.name}...")
            model.fit(X, y)

        self.is_fitted = True
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Weighted average of all model predictions"""
        if not self.is_fitted:
            raise ValueError("Models must be fitted before prediction")

        predictions = np.zeros(len(X))

        for model, weight in zip(self.models, self.weights):
            predictions += weight * model.predict(X)

        return predictions


class TacticalModel:
    """Complete tactical model combining prediction + allocation strategy"""

    def __init__(
        self,
        prediction_model: BaseModel,
        allocation_strategy: str = 'proportional',
        allocation_params: Dict[str, Any] = None
    ):
        self.prediction_model = prediction_model
        self.allocation_strategy = allocation_strategy
        self.allocation_params = allocation_params or {}

    def fit(self, X: pd.DataFrame, y: pd.Series):
        """Fit the prediction model"""
        print(f"Training {self.prediction_model.name}...")
        self.prediction_model.fit(X, y)
        return self

    def predict_returns(self, X: pd.DataFrame) -> np.ndarray:
        """Predict returns"""
        return self.prediction_model.predict(X)

    def predict_allocation(self, X: pd.DataFrame, **kwargs) -> np.ndarray:
        """Predict allocation based on strategy"""
        predicted_returns = self.predict_returns(X)

        # Convert to allocation based on strategy
        if self.allocation_strategy == 'simple_threshold':
            threshold = self.allocation_params.get('threshold', 0.0)
            allocations = np.where(predicted_returns > threshold, 1.0, 0.0)

        elif self.allocation_strategy == 'proportional':
            scale_factor = self.allocation_params.get('scale_factor', 100.0)
            allocations = predicted_returns * scale_factor
            allocations = np.clip(allocations, 0.0, 2.0)

        elif self.allocation_strategy == 'regime_based':
            # Requires regime indicator in kwargs
            regime = kwargs.get('regime_indicator')
            if regime is None:
                # Fall back to simple threshold
                allocations = np.where(predicted_returns > 0, 1.0, 0.0)
            else:
                allocations = np.zeros_like(predicted_returns)
                # Bullish regime + positive prediction
                mask_bullish = (predicted_returns > 0) & (regime > 0)
                allocations[mask_bullish] = 2.0
                # Neutral regime + positive prediction
                mask_neutral = (predicted_returns > 0) & (regime == 0)
                allocations[mask_neutral] = 1.0
                # Otherwise cash
                allocations[(predicted_returns <= 0) | (regime < 0)] = 0.0

        else:
            # Default: simple threshold
            allocations = np.where(predicted_returns > 0, 1.0, 0.0)

        return allocations


def create_model_suite() -> Dict[str, BaseModel]:
    """Create a suite of models to test"""
    models = {
        'ridge_weak': LinearModel(alpha=10.0, use_lasso=False),
        'ridge_strong': LinearModel(alpha=1.0, use_lasso=False),
        'lasso': LinearModel(alpha=0.1, use_lasso=True),
        'rf_shallow': RandomForestModel(n_estimators=50, max_depth=5),
        'rf_deep': RandomForestModel(n_estimators=100, max_depth=10),
        'gbm': GradientBoostingModel(n_estimators=100, learning_rate=0.05, max_depth=4),
    }
    return models
