# Analysis Notebooks

This directory contains Jupyter notebooks documenting my approach to the Hull Tactical Market Prediction competition.

## Notebooks

### 01. Exploratory Data Analysis
**File**: `01_exploratory_data_analysis.ipynb`

Initial exploration of the dataset:
- Data structure and features
- Target variable distribution
- Missing values analysis
- Feature correlations
- Volatility patterns
- Binary regime indicators

**Key findings**: Identified that volatility features are highly correlated with returns, and missing values show patterns suggesting regime-dependent features.

### 02. Feature Engineering
**File**: `02_feature_engineering.ipynb`

Creating engineered features:
- Lagged features (1, 2, 3, 5, 10 days)
- Rolling statistics (moving averages, volatility, Sharpe ratios)
- Interaction terms (volatility×sentiment, rates×market)
- Regime indicators from binary features
- Volatility-derived metrics

**Key findings**: Engineered features show stronger correlations than raw features. Created 80+ new features from 94 originals.

### 03. Model Experimentation
**File**: `03_model_experimentation.ipynb`

Testing different model approaches:
- Ridge Regression (various alphas)
- Lasso Regression
- Random Forest
- Gradient Boosting
- Feature importance analysis
- Directional accuracy evaluation

**Key findings**: Ridge Regression (alpha=10) performed best with 76% correlation and 78% directional accuracy. Complex models didn't improve much, suggesting engineered features already capture non-linearities.

### 04. Final Results
**File**: `04_final_results.ipynb`

Final model evaluation and strategy:
- Trained model performance
- Allocation strategy (simple threshold)
- Test set predictions
- Risk metrics and constraints
- Validation performance summary

**Key findings**: Achieved 7.3 Sharpe ratio on validation set, well within volatility constraint (0.65 < 1.20). Simple binary allocation outperformed complex strategies.

## How to Use

### Running the Notebooks

```bash
# Install Jupyter
pip install jupyter

# Launch Jupyter
jupyter notebook

# Navigate to notebooks/ directory and open any .ipynb file
```

### Running in Order

For the complete analysis flow:
1. Start with `01_exploratory_data_analysis.ipynb`
2. Then `02_feature_engineering.ipynb`
3. Followed by `03_model_experimentation.ipynb`
4. Finally `04_final_results.ipynb`

### Dependencies

All notebooks use the modules in `../src/`:
- `config.py` - Project configuration
- `data_loader.py` - Data loading utilities
- `feature_engineering.py` - Feature creation
- `models.py` - Model implementations
- `evaluation.py` - Performance metrics

## Key Insights

1. **Feature engineering matters more than model complexity**
   - 174 engineered features vs 94 raw features
   - Simple Ridge outperformed Random Forest and GBM

2. **Time-series validation is critical**
   - Used last 20% of data for validation
   - No look-ahead bias in feature construction

3. **Simple strategies can work best**
   - Binary allocation (long vs cash) beat proportional
   - Conservative exposure (50% average) managed risk well

4. **Volatility features are highly predictive**
   - V1-V13 features dominate importance
   - Lagged volatility captures regime changes

## Notebooks vs Source Code

The notebooks document my analysis process and experimentation. The actual production code is in `../src/`:

- **Notebooks**: Exploratory, experimental, documenting thought process
- **Source code**: Clean, production-ready, tested implementations

Both tell the same story but serve different purposes.

## Reproducing Results

To reproduce the analysis:
```bash
# Train the model
cd ../src
python train.py

# Test predictions
python test_model.py

# Then explore notebooks for detailed analysis
```

## Notes

- All code in notebooks can be run independently
- Results may vary slightly due to random seeds
- Notebooks show the journey, `src/` has the final implementation
