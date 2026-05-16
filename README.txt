# QuantGold: End-to-End Gold Price Forecasting ML Pipeline

A production-ready quantitative Machine Learning pipeline designed to forecast gold prices (`Target_XAU_USD`). The project leverages an advanced **XGBoost Regressor** and shifts the forecasting target from raw prices to **daily percentage returns** to overcome the extrapolation limitations inherent in tree-based algorithms. 

By restructuring the target and implementing professional data alignment, the prediction error (**RMSE**) was reduced from **$526.67** to **$106.03** (an ~80% optimization).

## 🚀 Key Features & Architectural Framework
* **Stationarity & Extrapolation Fix:** Solved the primary limitation of tree-based models (inability to predict all-time highs) by forecasting daily returns and dynamically reconstructing absolute prices.
* **Feature Interaction & Macro Drivers:** Evaluated critical financial and macroeconomic features, identifying `M2_MoneySupply` as a major positive driver and `FedFundsRate` as a dominant negative constraint.
* **Advanced Financial EDA:** Includes dynamic rolling correlations, market regime shift analysis (Backwardation vs. Contango), seasonality validation, and fat-tail/black-swan distribution checks.
* **Zero Data Leakage:** Implemented a strictly chronological Time-Series Split (80% Train / 20% Test) and engineered proper feature lagging (`shift(1)`) to ensure historical context predicts future events cleanly.

---

## 📊 Deep-Dive Exploratory Data Analysis (EDA)

The pipeline incorporates a 5-step advanced financial EDA engine:
1. **Data Hygiene & Profiling:** Automated validation checking for `NaN` and `Inf` values to guarantee pipeline stability.
2. **Univariate Distribution:** Analyzed the target variable's right-skewed distribution, showing that the model is exposed to fewer high-price outlier examples.
3. **Bivariate Macro Driving Analysis:** Discovered high Pearson correlation metrics with primary assets:
   * **Top Positive Drivers:** `GC=F` (Gold Futures), `GDXJ` (Junior Miners ETF), `M2_MoneySupply`.
   * **Top Negative Drivers:** `Futures_Basis`, `FedFundsRate`.
4. **Time-Series Memory (Autocorrelation):** Used ACF and PACF plots to identify price persistence and strong short-term momentum.
5. **Regime & Risk Analysis:** Measured asset returns under varying stress environments using `VIX` buckets (Low Fear vs. High Fear) and examined fat-tailed distributions against a theoretical normal curve to map market crash behaviors.

---

## 🤖 Modeling Strategy & Progression

### Iteration 1: Raw Price Baseline
* **Target:** `Target_XAU_USD` (Absolute Spot Price)
* **Architecture:** Standard XGBoost Regressor with time-series historical splits.
* **Result:** **RMSE: $526.67** | **MAE: $451.61**
* **Flaw:** Failed to predict new price peaks because tree-based models cannot extrapolate beyond the maximum value present in the training set.

### Iteration 2: Reconstructed Returns Model (Advanced Quant Approach)
* **Target:** `Target_Return` ($\Delta P_t / P_{t-1}$)
* **Architecture:** XGBoost trained strictly on lagged features to calculate the next day's return percentage.
* **Reconstruction Formula:** $$\text{Price}_{\text{Predicted}} = \text{Price}_{t-1} \times (1 + \text{Return}_{\text{Predicted}})$$
* **Result:** **RMSE: $106.03** | **MAE: $77.80**
* **Outcome:** The model successfully adapts to all-time highs and closely tracks dynamic market trends.

---

## 🛠️ Project Structure
```text
├── final_master_dataset.csv     # Master dataset containing macro and asset features
├── QuantGold_Pipeline.ipynb     # Complete Jupyter Notebook (EDA + Modeling)
├── requirements.txt             # Python dependencies
├── .gitignore                   # Files omitted from version control
└── README.md                    # Project documentation