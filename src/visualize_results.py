"""Visualization script for model results"""
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import pickle

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

import config

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (14, 10)


def visualize_training_results():
    """Create visualizations of training results"""
    # Load data
    train = pd.read_csv(config.TRAIN_FILE)

    # Load model
    model_path = config.MODELS_DIR / "tactical_model.pkl"
    with open(model_path, 'rb') as f:
        model_data = pickle.load(f)

    print("Creating visualizations...")

    # Create figure with subplots
    fig, axes = plt.subplots(3, 2, figsize=(16, 12))
    fig.suptitle('Hull Tactical Market Prediction - Model Analysis', fontsize=16, fontweight='bold')

    # 1. Target distribution
    ax = axes[0, 0]
    train['market_forward_excess_returns'].hist(bins=50, ax=ax, edgecolor='black', alpha=0.7)
    ax.set_title('Distribution of Excess Returns (Target)')
    ax.set_xlabel('Market Forward Excess Returns')
    ax.set_ylabel('Frequency')
    ax.axvline(0, color='red', linestyle='--', linewidth=2, label='Zero')
    ax.legend()

    # 2. Returns over time
    ax = axes[0, 1]
    ax.plot(train['date_id'], train['market_forward_excess_returns'], alpha=0.5, linewidth=0.5)
    ax.plot(train['date_id'], train['market_forward_excess_returns'].rolling(20).mean(),
            color='red', linewidth=2, label='20-day MA')
    ax.set_title('Excess Returns Over Time')
    ax.set_xlabel('Date ID')
    ax.set_ylabel('Excess Returns')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 3. Feature importance (top 15)
    ax = axes[1, 0]
    importance_df = model_data['model'].prediction_model.get_feature_importance()
    top_features = importance_df.head(15)
    ax.barh(range(len(top_features)), top_features['abs_coefficient'], color='steelblue', edgecolor='black')
    ax.set_yticks(range(len(top_features)))
    ax.set_yticklabels(top_features['feature'])
    ax.set_xlabel('Absolute Coefficient')
    ax.set_title('Top 15 Most Important Features')
    ax.invert_yaxis()

    # 4. Cumulative returns
    ax = axes[1, 1]
    cumulative_returns = (1 + train['market_forward_excess_returns']).cumprod()
    ax.plot(train['date_id'], cumulative_returns, linewidth=2, label='Excess Returns')
    ax.set_title('Cumulative Excess Returns')
    ax.set_xlabel('Date ID')
    ax.set_ylabel('Cumulative Value ($1 start)')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 5. Volatility over time
    ax = axes[2, 0]
    rolling_vol = train['market_forward_excess_returns'].rolling(20).std()
    ax.plot(train['date_id'], rolling_vol, color='purple', linewidth=1.5)
    ax.fill_between(train['date_id'], 0, rolling_vol, alpha=0.3, color='purple')
    ax.set_title('Rolling 20-Day Volatility')
    ax.set_xlabel('Date ID')
    ax.set_ylabel('Volatility')
    ax.grid(True, alpha=0.3)

    # 6. Feature group importance
    ax = axes[2, 1]
    importance_df['feature_group'] = importance_df['feature'].apply(lambda x: x[0] if len(x) > 0 else 'other')
    group_importance = importance_df.groupby('feature_group')['abs_coefficient'].sum().sort_values(ascending=False).head(10)
    ax.bar(range(len(group_importance)), group_importance.values, color='coral', edgecolor='black')
    ax.set_xticks(range(len(group_importance)))
    ax.set_xticklabels(group_importance.index, rotation=45)
    ax.set_ylabel('Total Absolute Coefficient')
    ax.set_title('Feature Importance by Group')
    ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()

    # Save figure
    output_path = config.PROJECT_ROOT / "model_analysis.png"
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"Visualization saved to: {output_path}")

    plt.show()


def visualize_test_predictions():
    """Visualize test predictions"""
    # Load test data and predictions
    test = pd.read_csv(config.TEST_FILE)
    predictions = pd.read_csv(config.SUBMISSIONS_DIR / "test_predictions.csv")

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Test Set Predictions', fontsize=16, fontweight='bold')

    # 1. Predicted returns
    ax = axes[0, 0]
    ax.bar(predictions['date_id'], predictions['predicted_excess_returns'],
           color=['green' if x > 0 else 'red' for x in predictions['predicted_excess_returns']],
           edgecolor='black', alpha=0.7)
    ax.axhline(0, color='black', linewidth=2, linestyle='--')
    ax.set_xlabel('Date ID')
    ax.set_ylabel('Predicted Excess Return')
    ax.set_title('Predicted Excess Returns by Day')
    ax.grid(True, alpha=0.3, axis='y')

    # 2. Allocations
    ax = axes[0, 1]
    colors = ['green' if x > 0.5 else 'orange' for x in predictions['allocation']]
    ax.bar(predictions['date_id'], predictions['allocation'], color=colors, edgecolor='black', alpha=0.7)
    ax.axhline(1.0, color='blue', linewidth=2, linestyle='--', label='Fully Invested')
    ax.axhline(0.0, color='red', linewidth=2, linestyle='--', label='Cash')
    ax.set_xlabel('Date ID')
    ax.set_ylabel('Allocation (0-2x)')
    ax.set_title('Tactical Allocation by Day')
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_ylim(-0.1, 1.5)

    # 3. Distribution of predictions
    ax = axes[1, 0]
    ax.hist(predictions['predicted_excess_returns'], bins=10, color='steelblue',
            edgecolor='black', alpha=0.7)
    ax.axvline(0, color='red', linewidth=2, linestyle='--', label='Zero')
    ax.set_xlabel('Predicted Excess Return')
    ax.set_ylabel('Frequency')
    ax.set_title('Distribution of Predictions')
    ax.legend()

    # 4. Strategy summary
    ax = axes[1, 1]
    ax.axis('off')

    summary_text = f"""
    TEST SET SUMMARY

    Total Days: {len(predictions)}

    Predictions:
    - Mean Return: {predictions['predicted_excess_returns'].mean():.4f}
    - Std Return: {predictions['predicted_excess_returns'].std():.4f}
    - Positive Days: {(predictions['predicted_excess_returns'] > 0).sum()}
    - Negative Days: {(predictions['predicted_excess_returns'] <= 0).sum()}

    Allocations:
    - Mean Allocation: {predictions['allocation'].mean():.2f}x
    - Days Invested (>50%): {(predictions['allocation'] > 0.5).sum()}
    - Days in Cash (<50%): {(predictions['allocation'] < 0.5).sum()}

    Strategy: Simple Threshold
    - Long (1x) if predicted return > 0
    - Cash (0x) otherwise
    """

    ax.text(0.1, 0.5, summary_text, fontsize=11, verticalalignment='center',
            family='monospace', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.tight_layout()

    # Save figure
    output_path = config.PROJECT_ROOT / "test_predictions.png"
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"Test visualization saved to: {output_path}")

    plt.show()


if __name__ == "__main__":
    print("="*80)
    print("CREATING VISUALIZATIONS")
    print("="*80)

    print("\n1. Training Results...")
    visualize_training_results()

    print("\n2. Test Predictions...")
    visualize_test_predictions()

    print("\n" + "="*80)
    print("VISUALIZATIONS COMPLETE")
    print("="*80)
