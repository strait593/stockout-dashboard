# Stockout Risk Dashboard

A Streamlit dashboard for exploring inventory stockout risk, comparing stock and demand across stores, and reviewing a simple reorder estimate. The project also includes notebooks for exploratory data analysis (EDA) and a separate logistic-regression experiment.

> This is an exploratory project, not a production inventory or forecasting system. Model output and reorder estimates should be validated against operational data before being used to make purchasing decisions.

## Project contents

| File | Purpose |
| --- | --- |
| `sample_app.py` | Streamlit dashboard, interactive risk predictor, and high-risk SKU report |
| `inventory_demand_stockout_risk.csv` | Dataset used by the dashboard and notebooks |
| `EDA.ipynb` | Dataset overview, missing-value check, numeric distributions, correlations, and demand boxplot |
| `model_construction.ipynb` | Logistic-regression experiment with a train/test split and classification metrics |
| `.vscode/settings.json` | VS Code Python environment and package-manager preferences |

## Dashboard capabilities

- Filter records by store, labeled stockout risk, weather impact, and promotion status.
- Review summary metrics for monitored items, labeled high-risk items, average days of supply, and suggested reorder units.
- Explore labeled risk across stores, stock versus daily demand, weather/promotion groupings, and random-forest feature importance.
- Enter a hypothetical SKU's stock, demand, lead time, supplier reliability, promotion status, and weather impact to view a model-estimated risk probability.
- Review the high-risk reorder priority queue and download the filtered queue as a CSV report.

The dashboard derives two additional fields:

- **Days of supply** = `current_stock / daily_demand`
- **Suggested reorder quantity** = `max(0, daily_demand * lead_time_days - current_stock)`

The reorder estimate is a simplified lead-time coverage calculation. It does not include safety stock, minimum order quantities, pack sizes, budget constraints, or supplier-specific ordering rules.

## Dataset

`inventory_demand_stockout_risk.csv` contains 2,800 records covering 20 stores. Each row represents a product/store observation with a date and a labeled stockout-risk outcome.

| Column | Description |
| --- | --- |
| `product_id` | Product identifier |
| `date` | Observation date |
| `store_id` | Store identifier |
| `current_stock` | Units currently in stock |
| `daily_demand` | Daily demand in units |
| `lead_time_days` | Supplier lead time in days |
| `supplier_reliability_score` | Supplier reliability score (60–99 in this dataset) |
| `promotion_active` | Whether a promotion is active (`Yes` / `No`) |
| `weather_impact` | Weather impact category (`Low`, `Medium`, `High`) |
| `stockout_risk` | Labeled outcome (`Yes` / `No`); the dashboard treats `Yes` as high risk |

The supplied data contains 690 `Yes` labels and 2,110 `No` labels. Numeric ranges include 0–499 units of current stock, 5–119 units of daily demand, and 1–14 days of lead time.

## Requirements and setup

Use Python 3.10 or newer. From this directory, create and activate a virtual environment, then install the dashboard dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install streamlit pandas numpy plotly scikit-learn
```

On Windows PowerShell, activate the environment with:

```powershell
.venv\Scripts\Activate.ps1
```

Run the dashboard from the project directory so the app can find the CSV file:

```bash
streamlit run sample_app.py
```

Streamlit will print a local URL (usually `http://localhost:8501`) to open in a browser.

### Running the notebooks

To run the EDA notebook, install Jupyter and its plotting dependencies in the same environment:

```bash
python -m pip install jupyter seaborn matplotlib
jupyter notebook
```

Open `EDA.ipynb` or `model_construction.ipynb` and run the cells from top to bottom. Keep the notebook server in this project directory so relative paths to the CSV resolve correctly. The model notebook uses `OneHotEncoder(sparse_output=False)`, available in scikit-learn 1.2 and newer.

## Model notes and limitations

The dashboard trains a `RandomForestClassifier` when the app starts, using the CSV's `stockout_risk` labels and six features: current stock, daily demand, lead time, supplier reliability, promotion status, and weather impact. It uses the full supplied dataset for fitting; the dashboard does not hold out data or report validation metrics. Its scenario probability is therefore an exploratory estimate, not a calibrated production probability.

The notebook is a separate `LogisticRegression` experiment. It one-hot encodes the input columns, makes an 80/20 train/test split, scales the features, and reports classification metrics. Its saved output reports 75.89% accuracy, but the reported recall for the `Yes` (stockout-risk) class is 0.00%. Because the positive class is important and accuracy alone hides this failure, the notebook result should not be treated as evidence that the model can identify at-risk inventory.

For operational use, validate labels and features, split data by time or by an appropriate business boundary, compare against a baseline, measure precision/recall for the `Yes` class, and calibrate probabilities before acting on predictions.

## Troubleshooting

- **CSV file not found:** Start Streamlit or Jupyter from the directory containing `sample_app.py` and `inventory_demand_stockout_risk.csv`.
- **`sparse_output` is an unexpected argument:** Upgrade scikit-learn to version 1.2 or newer in the notebook environment.
- **No records appear after filtering:** Check that at least one option is selected in the risk and weather filters and reset other sidebar filters.
- **The risk estimate does not match the labeled risk column:** The predictor estimates risk from the fitted random forest, while the table and risk filters use the dataset's existing `stockout_risk` labels.
