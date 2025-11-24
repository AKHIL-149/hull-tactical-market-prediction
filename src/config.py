"""Configuration file for Hull Tactical Market Prediction"""
import os
from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT
MODELS_DIR = PROJECT_ROOT / "models"
SUBMISSIONS_DIR = PROJECT_ROOT / "submissions"

# Ensure directories exist
MODELS_DIR.mkdir(exist_ok=True)
SUBMISSIONS_DIR.mkdir(exist_ok=True)

# Data files
TRAIN_FILE = DATA_DIR / "train.csv"
TEST_FILE = DATA_DIR / "test.csv"

# Feature groups
FEATURE_GROUPS = {
    'binary': [f'D{i}' for i in range(1, 10)],  # D1-D9: Binary/regime indicators
    'economic': [f'E{i}' for i in range(1, 21)],  # E1-E20: Macro economic
    'interest_rate': [f'I{i}' for i in range(1, 10)],  # I1-I9: Interest rate
    'market': [f'M{i}' for i in range(1, 19)],  # M1-M18: Market/technical
    'price': [f'P{i}' for i in range(1, 14)],  # P1-P13: Price/valuation
    'sentiment': [f'S{i}' for i in range(1, 13)],  # S1-S12: Sentiment
    'volatility': [f'V{i}' for i in range(1, 14)],  # V1-V13: Volatility
}

ALL_FEATURES = [f for group in FEATURE_GROUPS.values() for f in group]

# Target variables
TARGET_COLS = [
    'forward_returns',
    'risk_free_rate',
    'market_forward_excess_returns'
]

# Competition constraints
VOLATILITY_CONSTRAINT = 1.20  # Max 120% of market volatility
MIN_ALLOCATION = 0.0  # Minimum allocation (cash)
MAX_ALLOCATION = 2.0  # Maximum allocation (2x leverage)

# Model hyperparameters (to be tuned)
RANDOM_SEED = 42
VALIDATION_SPLIT = 0.2  # Use last 20% for validation
LOOKBACK_WINDOW = 20  # Days to look back for rolling features

# Inference settings
INFERENCE_TIMEOUT = 300  # 5 minutes as per competition rules
