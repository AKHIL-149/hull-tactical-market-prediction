"""Training pipeline for Hull Tactical Market Prediction"""
import sys
import pandas as pd
import numpy as np
from pathlib import Path
import pickle
import warnings
warnings.filterwarnings('ignore')

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

import config
from data_loader import DataLoader, prepare_features_and_target
from feature_engineering import FeatureEngineer, VolatilityManager
from models import (
    LinearModel, RandomForestModel, GradientBoostingModel,
    EnsembleModel, TacticalModel, create_model_suite
)
from evaluation import PerformanceEvaluator, AllocationStrategy


def train_baseline_models():
    """Train and evaluate baseline models"""
    print("="*80)
    print("HULL TACTICAL MARKET PREDICTION - TRAINING PIPELINE")
    print("="*80)

    # Load data
    print("\n1. Loading data...")
    loader = DataLoader()
    train_df, test_df = loader.load_data()

    # Feature engineering
    print("\n2. Engineering features...")
    engineer = FeatureEngineer(lookback_window=config.LOOKBACK_WINDOW)
    train_enhanced = engineer.create_all_features(train_df)

    # Prepare features and target
    print("\n3. Preparing features and target...")

    # Get all feature columns (original + engineered)
    exclude_cols = ['date_id'] + config.TARGET_COLS
    feature_cols = [col for col in train_enhanced.columns if col not in exclude_cols]
    print(f"   Total features: {len(feature_cols)}")

    # Handle missing values from rolling features
    train_enhanced = train_enhanced.fillna(method='ffill').fillna(0)

    # Create time-based train/validation split
    # Use last 20% for validation to simulate forward-testing
    split_idx = int(len(train_enhanced) * 0.8)
    train_data = train_enhanced.iloc[:split_idx]
    val_data = train_enhanced.iloc[split_idx:]

    print(f"   Train samples: {len(train_data)}")
    print(f"   Validation samples: {len(val_data)}")

    # Prepare X and y
    X_train = train_data[feature_cols]
    y_train = train_data['market_forward_excess_returns']
    X_val = val_data[feature_cols]
    y_val = val_data['market_forward_excess_returns']

    # Train models
    print("\n4. Training models...")
    models = create_model_suite()
    trained_models = {}
    val_predictions = {}

    for name, model in models.items():
        print(f"\n   Training {name}...")
        try:
            model.fit(X_train, y_train)
            y_pred = model.predict(X_val)
            val_predictions[name] = y_pred
            trained_models[name] = model
            print(f"   [OK] {name} trained successfully")
        except Exception as e:
            print(f"   [FAIL] {name} failed: {str(e)}")

    # Evaluate prediction quality
    print("\n5. Evaluating predictions...")
    evaluator = PerformanceEvaluator()

    best_model_name = None
    best_correlation = -1

    for name, y_pred in val_predictions.items():
        metrics = evaluator.evaluate_predictions(y_val, y_pred)
        print(f"\n   {name}:")
        print(f"      RMSE: {metrics['rmse']:.6f}")
        print(f"      MAE: {metrics['mae']:.6f}")
        print(f"      R²: {metrics['r2']:.4f}")
        print(f"      Correlation: {metrics['correlation']:.4f}")
        print(f"      Directional Accuracy: {metrics['directional_accuracy']:.2%}")

        if metrics['correlation'] > best_correlation:
            best_correlation = metrics['correlation']
            best_model_name = name

    print(f"\n   Best model by correlation: {best_model_name}")

    # Test allocation strategies
    print("\n6. Testing allocation strategies...")
    allocation_strategy = AllocationStrategy()

    # Get market returns and risk-free rate for validation period
    market_returns = val_data['forward_returns'].reset_index(drop=True)
    risk_free_rate = val_data['risk_free_rate'].reset_index(drop=True)

    # Test different strategies with best model
    best_predictions = val_predictions[best_model_name]

    strategies_to_test = {
        'simple_threshold': allocation_strategy.simple_threshold_allocation(
            pd.Series(best_predictions, index=market_returns.index), threshold=0.0
        ),
        'proportional': allocation_strategy.proportional_allocation(
            pd.Series(best_predictions, index=market_returns.index), scale_factor=100.0
        ),
    }

    best_sharpe = -np.inf
    best_strategy_name = None

    for strategy_name, allocations in strategies_to_test.items():
        print(f"\n   Strategy: {strategy_name}")
        metrics = evaluator.calculate_portfolio_metrics(
            allocations, market_returns, risk_free_rate
        )

        print(f"      Sharpe Ratio: {metrics['sharpe_ratio']:.3f}")
        print(f"      Annualized Return: {metrics['annualized_return']*100:.2f}%")
        print(f"      Volatility Ratio: {metrics['volatility_ratio']:.2f}x")
        print(f"      Avg Allocation: {metrics['avg_allocation']:.2f}x")

        # Check volatility constraint
        constraint_ok, vol_ratio = evaluator.check_volatility_constraint(
            allocations, market_returns, risk_free_rate
        )
        print(f"      Volatility Constraint: {'[PASS]' if constraint_ok else '[FAIL]'} ({vol_ratio:.2f})")

        if metrics['sharpe_ratio'] > best_sharpe and constraint_ok:
            best_sharpe = metrics['sharpe_ratio']
            best_strategy_name = strategy_name

    print(f"\n   Best strategy: {best_strategy_name} (Sharpe: {best_sharpe:.3f})")

    # Create final tactical model
    print("\n7. Creating final tactical model...")
    final_model = TacticalModel(
        prediction_model=trained_models[best_model_name],
        allocation_strategy=best_strategy_name,
        allocation_params={
            'threshold': 0.0,
            'scale_factor': 100.0
        }
    )

    # Save model
    model_path = config.MODELS_DIR / "tactical_model.pkl"
    print(f"\n8. Saving model to {model_path}...")
    with open(model_path, 'wb') as f:
        pickle.dump({
            'model': final_model,
            'feature_cols': feature_cols,
            'feature_engineer': engineer,
            'best_model_name': best_model_name,
            'best_strategy_name': best_strategy_name,
            'val_metrics': metrics
        }, f)

    print("\n" + "="*80)
    print("TRAINING COMPLETE")
    print("="*80)

    return final_model, feature_cols, engineer


def analyze_feature_importance(model, feature_cols, top_n=20):
    """Analyze and display feature importance"""
    print("\n" + "="*80)
    print("FEATURE IMPORTANCE ANALYSIS")
    print("="*80)

    importance_df = model.prediction_model.get_feature_importance()

    if importance_df is not None:
        print(f"\nTop {top_n} most important features:")
        print(importance_df.head(top_n).to_string(index=False))

        # Group by feature type
        importance_df['feature_type'] = importance_df['feature'].apply(
            lambda x: x[0] if len(x) > 0 else 'other'
        )

        print("\nImportance by feature group:")
        agg_col = 'importance' if 'importance' in importance_df.columns else 'abs_coefficient'
        group_importance = importance_df.groupby('feature_type')[agg_col].sum().sort_values(ascending=False)
        print(group_importance)


if __name__ == "__main__":
    # Train models
    model, feature_cols, engineer = train_baseline_models()

    # Analyze feature importance
    analyze_feature_importance(model, feature_cols)

    print("\n[OK] Model ready for inference!")
    print(f"[OK] Saved to: {config.MODELS_DIR / 'tactical_model.pkl'}")
