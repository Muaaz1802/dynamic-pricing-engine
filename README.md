# Dynamic Pricing Engine
**Demand Forecasting & Non-Linear Optimization for E-Commerce**

B.Tech CSE (AI/ML) Honors Project | Syed Muaaz | RCOEM Nagpur | 2027

---

## Overview

Static prices leave money on the table. This project models how demand responds to price changes (elasticity), then solves for the revenue-maximizing price per SKU using non-linear optimization — constrained by margins and competition.

**Pipeline:**
```
Dataset → EDA → Feature Engineering → XGBoost + LightGBM → Ensemble → SLSQP Optimizer → Revenue Analysis → Streamlit
```

---

## Project Structure

```
honors-project/
├── dynamic_pricing.ipynb        # Full pipeline — run this first
├── app.py                       # Streamlit dashboard (5 pages)
├── data/
│   └── synthetic_ecommerce.csv  # 50,000 rows, 18 columns (pre-generated)
├── models/                      # Auto-created by notebook
│   ├── xgb_model.pkl
│   ├── lgbm_models.pkl
│   ├── ensemble_meta.pkl
│   ├── xgb_shap_values.npy
│   ├── metrics.pkl
│   ├── feature_cols.pkl
│   └── analysis_results.pkl
├── .venv/                       # Virtual environment
└── requirements.txt
```

---

## Quickstart

```bash
# Create and activate virtual environment
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Step 1: Run the notebook (EDA → training → analysis → saves artifacts)
jupyter notebook dynamic_pricing.ipynb

# Step 2: Launch dashboard
streamlit run app.py
```

> The Streamlit dashboard's **Live Price Optimizer** page works without training.
> All other pages require the notebook to be run first.

---

## Dataset Schema

50,000 synthetic transactions across 200 SKUs, 2 years (2022–2023).

| Column | Type | Description |
|---|---|---|
| `transaction_id` | UUID | Unique row identifier |
| `date` | datetime | Transaction date |
| `product_id` | int | 200 unique SKUs |
| `category` | str | Electronics, Apparel, Home & Kitchen, Books, Beauty, Sports |
| `base_price` | float | Anchor price per SKU |
| `actual_price` | float | Price shown to customer |
| `discount_pct` | float | 0–40% discount applied |
| `units_sold` | int | Demand — primary target variable |
| `competitor_price` | float | Simulated competitor price |
| `stock_level` | int | Inventory at time of sale |
| `is_weekend` | bool | Weekend flag |
| `is_holiday` | bool | Indian public holiday flag |
| `marketing_spend` | float | Ad spend (INR) |
| `avg_rating` | float | Product rating 1.0–5.0 |
| `review_count` | int | Number of reviews |
| `page_views` | int | Product page traffic |
| `region` | str | Mumbai, Delhi, Bengaluru, Hyderabad, Chennai |
| `season` | str | Q1–Q4 |

**Demand generation formula:**
```
units_sold = base_demand × (actual_price / base_price)^(−elasticity) × seasonal_factor × holiday_multiplier × noise
```

| Category | Elasticity |
|---|---|
| Electronics | −1.8 |
| Apparel | −2.3 |
| Home & Kitchen | −1.5 |
| Books | −1.2 |
| Beauty | −2.0 |
| Sports | −1.7 |

---

## Notebook Phases

| Phase | Content |
|---|---|
| 1 | Load & validate dataset |
| 2 | EDA — violin plots, log-log elasticity, revenue heatmaps, correlation matrix, outlier detection |
| 3 | Feature engineering — temporal lags, rolling stats, price ratios, cyclic encoding, interaction terms |
| 4A | XGBoost — Optuna tuning (80 trials), SHAP explainability |
| 4B | LightGBM — 5-fold CV |
| 4C | Ridge stacking ensemble |
| 5 | SLSQP non-linear price optimizer |
| 6 | Revenue impact analysis — static vs discount vs dynamic |

---

## Optimization

Maximizes `Revenue(p) = p × D̂(p, context)` via SLSQP (Sequential Least Squares Programming):

```python
result = minimize(
    fun=lambda p: -(p * demand(p, context)),
    x0=base_price,
    method='SLSQP',
    bounds=[(p_min, p_max)],
    constraints=[margin_floor_constraint, competitive_proximity_constraint]
)
```

**Why SLSQP:** Revenue is non-convex (power-law demand × price). Standard linear solvers fail. SLSQP handles non-convex objectives with inequality constraints.

---

## Model Targets

| Model | RMSE | R² |
|---|---|---|
| XGBoost | < 12 | > 0.82 |
| LightGBM | < 13 | > 0.80 |
| Ensemble | < 10 | > 0.87 |

## Expected Revenue Lift

| Category | Lift |
|---|---|
| Apparel | 15–22% |
| Beauty | 12–18% |
| Home & Kitchen | 10–16% |
| Electronics | 8–14% |
| Sports | 9–15% |
| Books | 5–9% |

---

## Dashboard Pages

| Page | Content |
|---|---|
| Overview | KPI cards, revenue timeline, category summary table |
| Demand Explorer | Per-SKU elasticity curve, rolling demand trend, feature correlations |
| Live Price Optimizer | Interactive SLSQP — input constraints, get p*, revenue curve |
| Revenue Impact | Category/region/season breakdown, heatmap, base vs optimal price scatter |
| Model Insights | Metrics table, SHAP importance, revenue lift distribution |

---

## Requirements

```
numpy, pandas, scikit-learn, scipy, faker
xgboost, lightgbm, optuna, shap
plotly, matplotlib, streamlit
```
