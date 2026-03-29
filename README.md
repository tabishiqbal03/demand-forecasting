# Multi-Product Demand Forecasting for Inventory Planning

A demand forecasting system built on the M5 Walmart dataset, tackling real-world challenges like high-cardinality product-store combinations, intermittent demand patterns, and cold-start items, with an interactive dashboard that translates forecast error into inventory cost estimates.

---

## The Problem

Forecasting demand for a single product is straightforward. Forecasting it across hundreds of products, multiple stores, and varying demand patterns, including items that sell zero units most days, is where things get genuinely difficult.

This project works through that problem using the [M5 Forecasting dataset](https://www.kaggle.com/competitions/m5-forecasting-accuracy) (Walmart store sales), using a subset of 3 stores × 50 products to keep computation manageable while preserving the core challenges.

**Three models are trained and compared:**

* Linear Regression, an interpretable baseline
* SARIMA, a classical time-series model (top 20 high-volume series)
* LightGBM, a gradient boosting model for best overall performance

---

## Results

| Model             |       MAE |      RMSE | Notes             |
| ----------------- | --------: | --------: | ----------------- |
| Linear Regression |     4.271 |     6.666 | Baseline          |
| SARIMA            |     5.642 |     8.905 | Top-20 items only |
| LightGBM          | **4.025** | **6.257** | Full dataset      |

**By demand segment (LightGBM):**

| Segment      |   MAE | Notes                |
| ------------ | ----: | -------------------- |
| High demand  | 4.080 | Strong performance   |
| Intermittent | 3.646 | Hardest but improved |

*Evaluated on a time-based holdout set (March 2016 onwards).*

---

## Key Findings

* LightGBM outperforms the linear baseline by about 5.8% MAE, showing the value of non-linear models in retail forecasting
* Feature-based models perform better than classical time-series approaches due to high-cardinality data and external factors like pricing and calendar effects
* SARIMA performs worse overall and does not scale well across all series, highlighting limitations of traditional methods in larger datasets
* Intermittent demand remains the hardest problem, with all models struggling on zero-heavy series
* Improvements in forecast accuracy translate into reduced overstocking and lower inventory holding costs

---

## Dashboard Preview

Screenshots of the dashboard are included in the **`Dashboard_screenshots/`** folder in this repository.

These include:

* Demand pattern breakdown
* Forecast vs actual comparisons
* Model performance tables
* Segment-level analysis

---

## Project Structure

```bash
demand-forecasting/
│
├── app.py
├── train.py
├── utils.py
├── requirements.txt
│
├── data/
├── models/
├── plots/
├── Dashboard_screenshots/
```

---

## Setup & Running Locally

### 1. Clone the repo

```bash
git clone https://github.com/tabishiqbal03/demand-forecasting.git
cd demand-forecasting
```

### 2. Create a virtual environment

```bash
python -m venv venv
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Download the data

From Kaggle (M5 Forecasting Accuracy dataset):

* sales_train_validation.csv
* calendar.csv
* sell_prices.csv

Place them in a `data/` folder.

---

### 5. Train the models

```bash
python train.py
```

---

### 6. Run the dashboard

```bash
streamlit run app.py
```

---

## Technical Approach

### Demand Classification

Each product-store series is grouped into:

* High demand
* Intermittent demand

This allows for more realistic evaluation rather than relying on a single global error metric.

---

### Feature Engineering

* Lag features (7, 14, 28 days)
* Rolling statistics
* Calendar-based features
* Price-based features

All features are computed per (store, item) group to avoid leakage.

---

### Model Design

* Linear Regression provides a simple baseline
* SARIMA captures temporal structure on high-volume series
* LightGBM handles non-linear interactions and scales across all products

---

### Train/Test Split

A time-based split is used to reflect real-world forecasting:

* Train: before March 2016
* Test: after March 2016

---

## Technologies

* Python 3.11
* pandas / numpy
* scikit-learn
* LightGBM
* statsmodels (SARIMA)
* Streamlit

---

## Limitations & Future Work

* Intermittent demand requires specialised models such as Croston’s method
* Cold-start items lack sufficient historical data
* No hyperparameter tuning applied
* Could be extended with hierarchical forecasting

---

## Author

GitHub: https://github.com/tabishiqbal03

