"""Standalone test script for the trained model"""
import sys
import pandas as pd
import polars as pl
import pickle
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

import config
from feature_engineering import FeatureEngineer


def test_model():
    """Test the trained model on test data"""
    print("="*80)
    print("MODEL TEST")
    print("="*80)

    # Load model
    print("\n1. Loading model...")
    model_path = config.MODELS_DIR / "tactical_model.pkl"

    if not model_path.exists():
        print(f"ERROR: Model not found at {model_path}")
        print("Please run train.py first!")
        return

    with open(model_path, 'rb') as f:
        model_data = pickle.load(f)

    model = model_data['model']
    feature_cols = model_data['feature_cols']
    feature_engineer = model_data['feature_engineer']

    print(f"   [OK] Model loaded: {model_data['best_model_name']}")
    print(f"   [OK] Strategy: {model_data['best_strategy_name']}")
    print(f"   [OK] Features: {len(feature_cols)}")

    # Load test data
    print("\n2. Loading test data...")
    test_df = pd.read_csv(config.TEST_FILE)
    print(f"   Test shape: {test_df.shape}")

    # Apply feature engineering
    print("\n3. Applying feature engineering...")
    test_enhanced = feature_engineer.create_all_features(test_df)
    test_enhanced = test_enhanced.fillna(method='ffill').fillna(0)

    # Ensure all required features exist
    missing_features = [col for col in feature_cols if col not in test_enhanced.columns]
    if missing_features:
        print(f"   Adding {len(missing_features)} missing features...")
        for col in missing_features:
            test_enhanced[col] = 0.0

    X_test = test_enhanced[feature_cols]

    # Make predictions
    print("\n4. Making predictions...")
    predicted_returns = model.predict_returns(X_test)
    predicted_allocations = model.predict_allocation(X_test)

    # Create results DataFrame
    results = pd.DataFrame({
        'date_id': test_df['date_id'],
        'predicted_excess_returns': predicted_returns,
        'allocation': predicted_allocations
    })

    print("\n5. Prediction Results:")
    print(results.to_string(index=False))

    # Analyze predictions
    print("\n6. Prediction Statistics:")
    print(f"   Predicted Returns - Mean: {predicted_returns.mean():.6f}")
    print(f"   Predicted Returns - Std: {predicted_returns.std():.6f}")
    print(f"   Predicted Returns - Min: {predicted_returns.min():.6f}")
    print(f"   Predicted Returns - Max: {predicted_returns.max():.6f}")
    print(f"\n   Allocations - Mean: {predicted_allocations.mean():.2f}x")
    print(f"   Allocations - Min: {predicted_allocations.min():.2f}x")
    print(f"   Allocations - Max: {predicted_allocations.max():.2f}x")

    # Check constraints
    print("\n7. Constraint Checks:")
    min_alloc_check = predicted_allocations.min() >= config.MIN_ALLOCATION
    max_alloc_check = predicted_allocations.max() <= config.MAX_ALLOCATION

    print(f"   Min Allocation >= {config.MIN_ALLOCATION}: {'[OK]' if min_alloc_check else '[FAIL]'}")
    print(f"   Max Allocation <= {config.MAX_ALLOCATION}: {'[OK]' if max_alloc_check else '[FAIL]'}")

    # Save predictions
    output_file = config.SUBMISSIONS_DIR / "test_predictions.csv"
    results.to_csv(output_file, index=False)
    print(f"\n8. Predictions saved to: {output_file}")

    print("\n" + "="*80)
    print("TEST COMPLETE")
    print("="*80)

    return results


if __name__ == "__main__":
    test_model()
