"""Inference server for Hull Tactical Market Prediction"""
import sys
from pathlib import Path
import pickle
import pandas as pd
import polars as pl
import numpy as np
import warnings
warnings.filterwarnings('ignore')

# Add paths
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(project_root / "src"))

try:
    from kaggle_evaluation.core.templates import InferenceServer
    from kaggle_evaluation.default_gateway import DefaultGateway
except ImportError:
    # For testing without the competition framework
    InferenceServer = None
    DefaultGateway = None

import config


class HullTacticalInferenceServer(InferenceServer if InferenceServer else object):
    """Inference server for Hull Tactical Market Prediction

    This server loads the trained tactical model and makes predictions
    on incoming data batches from the gateway.
    """

    def __init__(self):
        self.model = None
        self.feature_cols = None
        self.feature_engineer = None
        self.is_loaded = False

        # Define predict function for InferenceServer
        def predict(batch: pl.DataFrame) -> pl.DataFrame:
            return self.predict(batch)

        # Initialize InferenceServer with predict function as endpoint
        if InferenceServer:
            super().__init__(predict)

        # Load model immediately after initialization
        self.load_model()

    def load_model(self):
        """Load the trained model and feature engineering pipeline"""
        if self.is_loaded:
            return

        print("Loading tactical model...")
        model_path = config.MODELS_DIR / "tactical_model.pkl"

        if not model_path.exists():
            raise FileNotFoundError(
                f"Model not found at {model_path}. "
                "Please run train.py first to create the model."
            )

        with open(model_path, 'rb') as f:
            model_data = pickle.load(f)

        self.model = model_data['model']
        self.feature_cols = model_data['feature_cols']
        self.feature_engineer = model_data['feature_engineer']

        print(f"[OK] Model loaded: {model_data['best_model_name']}")
        print(f"[OK] Strategy: {model_data['best_strategy_name']}")
        print(f"[OK] Features: {len(self.feature_cols)}")

        self.is_loaded = True

    def predict(self, batch: pl.DataFrame) -> pl.DataFrame:
        """Make predictions for a batch of data

        Args:
            batch: Polars DataFrame with features for prediction

        Returns:
            Polars DataFrame with predictions
        """
        # Load model if not already loaded
        if not self.is_loaded:
            self.load_model()

        # Convert to pandas for compatibility with our pipeline
        batch_pd = batch.to_pandas()

        # Apply feature engineering
        batch_enhanced = self.feature_engineer.create_all_features(batch_pd)

        # Handle missing values
        batch_enhanced = batch_enhanced.fillna(method='ffill').fillna(0)

        # Extract features (ensure same order as training)
        # Some feature columns might not exist after engineering, so only use available ones
        available_features = [col for col in self.feature_cols if col in batch_enhanced.columns]

        # If we're missing critical features, fill with zeros
        missing_features = [col for col in self.feature_cols if col not in batch_enhanced.columns]
        if missing_features:
            for col in missing_features:
                batch_enhanced[col] = 0.0

        X = batch_enhanced[self.feature_cols]

        # Make predictions
        predicted_returns = self.model.predict_returns(X)

        # Convert to allocations
        allocations = self.model.predict_allocation(X)

        # Create output DataFrame matching expected format
        predictions = pl.DataFrame({
            'date_id': batch['date_id'],
            'predicted_excess_returns': predicted_returns,
            'allocation': allocations
        })

        return predictions

    def _get_gateway_for_test(self, data_paths=None, file_share_dir=None, *args, **kwargs):
        """Return the gateway instance for testing (required by InferenceServer)"""
        if DefaultGateway:
            return DefaultGateway(data_paths=data_paths)
        return None

    def serve(self):
        """Start the inference server"""
        print("Starting Hull Tactical Inference Server...")

        # Model already loaded in __init__

        # Start gRPC server (handled by parent class)
        if InferenceServer:
            print("Server ready to receive requests...")
            super().serve()
        else:
            print("Competition framework not available. Use --mode test for local testing.")


def run_local_test():
    """Run local test of the inference server"""
    print("="*80)
    print("LOCAL INFERENCE SERVER TEST")
    print("="*80)

    # Load test data first (before creating server to avoid loading model unnecessarily)
    print("\nLoading test data...")
    test_df = pd.read_csv(config.TEST_FILE)
    test_pl = pl.from_pandas(test_df)
    print(f"Test data shape: {test_pl.shape}")

    # Create inference server (will load model automatically)
    print("\nInitializing server...")
    server = HullTacticalInferenceServer()

    # Make predictions
    print("\nMaking predictions...")
    predictions = server.predict(test_pl)

    print("\nPredictions:")
    # Convert to pandas for better Windows console compatibility
    print(predictions.to_pandas().to_string(index=False))

    # Analyze predictions
    print("\nPrediction Statistics:")
    print(f"  Predicted Returns - Mean: {predictions['predicted_excess_returns'].mean():.6f}")
    print(f"  Predicted Returns - Std: {predictions['predicted_excess_returns'].std():.6f}")
    print(f"  Allocations - Mean: {predictions['allocation'].mean():.2f}x")
    print(f"  Allocations - Min: {predictions['allocation'].min():.2f}x")
    print(f"  Allocations - Max: {predictions['allocation'].max():.2f}x")

    # Check constraints
    max_allocation = predictions['allocation'].max()
    min_allocation = predictions['allocation'].min()

    print("\nConstraint Checks:")
    print(f"  Min Allocation (should be >= 0.0): {min_allocation:.2f} {'[OK]' if min_allocation >= 0 else '[FAIL]'}")
    print(f"  Max Allocation (should be <= 2.0): {max_allocation:.2f} {'[OK]' if max_allocation <= 2.0 else '[FAIL]'}")

    print("\n" + "="*80)
    print("LOCAL TEST COMPLETE")
    print("="*80)

    return predictions


def run_with_gateway():
    """Run inference server with the competition gateway"""
    if not InferenceServer or not DefaultGateway:
        print("Competition framework not available.")
        print("Please ensure kaggle_evaluation module is in the project.")
        return

    print("="*80)
    print("RUNNING WITH COMPETITION GATEWAY")
    print("="*80)

    # Create inference server (will load model automatically)
    print("\nInitializing server...")
    server = HullTacticalInferenceServer()

    # Run with local gateway for testing
    print("\nStarting local gateway test...")
    server.run_local_gateway()

    print("\n" + "="*80)
    print("GATEWAY TEST COMPLETE")
    print("="*80)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Hull Tactical Inference Server")
    parser.add_argument(
        '--mode',
        choices=['test', 'gateway', 'serve'],
        default='test',
        help='Mode to run: test (local test), gateway (test with gateway), serve (production)'
    )

    args = parser.parse_args()

    if args.mode == 'test':
        run_local_test()
    elif args.mode == 'gateway':
        run_with_gateway()
    elif args.mode == 'serve':
        server = HullTacticalInferenceServer()
        server.serve()
