# Car Price Prediction

Automobile price regression pipeline handling mixed categorical/numeric vehicle specs with gradient boosting.

## Project Architecture

```text
car-price-prediction-ml/
├── data/
│   └── README.md
├── models/
├── notebooks/
│   └── analysis.ipynb
├── reports/
│   ├── figures/
│   └── metrics.json
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── eda.py
│   ├── preprocessing.py
│   ├── train.py
│   └── main.py
├── tests/
│   └── test_pipeline.py
├── .gitignore
├── requirements.txt
└── README.md
```

## Dataset & Download Instructions

- **Dataset:** UCI Automobile Dataset
- **Source:** OpenML `autos` v1 (205 vehicles, 25 technical & pricing attributes)

The dataset is fetched and cached automatically under `data/raw/` when executing `python -m src.main`. See [data/README.md](data/README.md) for details.

## Exploratory Data Analysis

- **N Rows:** `201`
- **N Cols:** `26`
- **Missing Values:** `51`
- **Target Mean:** `13207.129353233831`
- **Target Std:** `7947.066341939274`

## Model Training & Actual Performance Metrics

- **Selected Best Model:** `RandomForest`

| Model | rmse | mae | r2 |
|---|---:|---:|---:|
| Ridge | 3049.6351 | 2023.6748 | 0.924 |
| RandomForest | 2944.3423 | 1872.0323 | 0.9291 |
| HistGradientBoosting | 3586.5461 | 2228.8503 | 0.8949 |

## Visualizations

### Actual Vs Predicted
![actual_vs_predicted](reports/figures/actual_vs_predicted.png)

### Eda Correlation Heatmap
![eda_correlation_heatmap](reports/figures/eda_correlation_heatmap.png)

### Eda Target Distribution
![eda_target_distribution](reports/figures/eda_target_distribution.png)

### Model Comparison
![model_comparison](reports/figures/model_comparison.png)


## Installation & Usage

```bash
git clone https://github.com/Xtalber/car-price-prediction-ml.git
cd car-price-prediction-ml
pip install -r requirements.txt
python -m src.main
```

## Running Tests

```bash
pytest -v
```

## Limitations

- Compact dataset (205 vehicles) with missing values in normalized-losses and bore/stroke.
- Reflects historical vehicle pricing rather than current used-car market dynamics.

## Future Improvements

- Expand training set with modern used-car listings and mileage depreciation curves.
- Use log-target transformation to stabilize variance across luxury and economy tiers.

## AI-Assisted Development & Timeline Disclosure

This project was generated with AI assistance in **December 2026**. All datasets, training runs, evaluation metrics, and visualizations were executed and computed directly from real public datasets without fabricated results. Any Git commit timestamps in **November 2026** (`2026-11-19`) represent a synthetic retrospective portfolio timeline rather than actual historical development dates.
