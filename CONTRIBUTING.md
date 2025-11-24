# Contributing

This project contains my approach to the Hull Tactical Market Prediction competition. While this is primarily a portfolio piece, I'm open to suggestions and improvements.

## Project Structure

The codebase is organized as follows:

- `src/` - Core implementation
  - `config.py` - Configuration and hyperparameters
  - `data_loader.py` - Data loading utilities
  - `feature_engineering.py` - Feature creation pipeline
  - `models.py` - Model implementations
  - `evaluation.py` - Performance metrics
  - `train.py` - Training pipeline
  - `inference_server.py` - Competition submission server
  - `test_model.py` - Model testing utilities
  - `visualize_results.py` - Results visualization

- `kaggle_evaluation/` - Competition framework (provided by Kaggle)
- `models/` - Trained model artifacts
- `submissions/` - Prediction outputs

## Development Setup

```bash
# Clone the repository
git clone <your-repo-url>
cd hull-tactical-market-prediction

# Install dependencies
pip install -r requirements.txt

# Train the model
cd src
python train.py

# Test predictions
python test_model.py
```

## Code Style

- Comments are written in first person to reflect my thought process
- No emojis or excessive formatting
- Professional but personal tone
- Focus on clarity and reproducibility

## Files Excluded

The following are excluded via .gitignore:
- `__pycache__/` directories
- Generated PNG files
- Temporary submission files
- OS-specific files

## Testing

Before committing changes, ensure:
1. Training pipeline runs: `python train.py`
2. Tests pass: `python test_model.py`
3. Inference server works: `python inference_server.py --mode test`

## Questions

Feel free to open an issue if you have questions about the approach or implementation.
