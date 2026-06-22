# Methodology

## 3. Methodology

This study proposes a comprehensive machine learning pipeline for short-term forecasting of particulate matter concentrations (PM₂.₅ and PM₁₀) across five industrial cities in Chhattisgarh, India. The methodology encompasses five principal phases: (i) study area description and data acquisition, (ii) data preprocessing and quality control, (iii) temporal feature engineering, (iv) multi-model training and selection, and (v) seasonal performance evaluation. The overall workflow is illustrated in Figure 1.

---

### 3.1 Study Area

The study is conducted across five major urban and industrial monitoring stations located in the state of Chhattisgarh, central India:

| Station | Classification | Latitude (approx.) | Longitude (approx.) |
|---|---|---|---|
| **Bhilai** | Industrial / Steel township | 21.21° N | 81.43° E |
| **Bilaspur** | Urban commercial | 22.09° N | 82.14° E |
| **Korba** | Heavy industrial / Power sector | 22.35° N | 82.68° E |
| **Raigarh** | Industrial / Energy sector | 21.90° N | 83.40° E |
| **Raipur** | State capital / Mixed urban | 21.25° N | 81.63° E |

#### 3.1.1 City-Specific Forecasting Profiles

The forecasting models are tailored to the distinct emission landscapes of each station:

*   **Bhilai (Industrial/Steel Township):** Forecasts focus on the interaction between major steel plant emissions and residential micro-climates, capturing the diurnal shift in particulate concentrations across the planned township layout.
*   **Bilaspur (Urban Commercial):** Forecasts are primarily driven by vehicular traffic dynamics and commercial energy consumption, reflecting the high-density urban transport corridors.
*   **Korba (Heavy Industrial/Power Sector):** As a peak-load industrial hub, the forecast targets high-magnitude particulate events stemming from coal-fired power generation and large-scale mining logistics.
*   **Raigarh (Industrial/Energy Sector):** Forecasts model the air quality impact of a concentrated cluster of sponge iron and power plants, where seasonal winds play a critical role in pollutant dispersion along the Mand river valley.
*   **Raipur (State Capital/Mixed Urban):** The forecasting profile integrates diverse pollution sources, including rapid infrastructure construction, heavy regional traffic, and small-to-medium scale industries on the city periphery.

Chhattisgarh is one of India's most industrially dense states, with a significant concentration of steel plants, coal-fired power stations, and cement industries. This creates a unique air quality challenge where particulate pollution levels exhibit strong seasonal variability driven by industrial activity, agricultural burning, and the Southwest Monsoon. The diversity of emission profiles across the five cities provides an ideal testbed for evaluating model generalisability.

---

### 3.2 Data Acquisition and Description

Continuous ambient air quality monitoring data were acquired from automatic monitoring stations operated under the National Ambient Air Quality Monitoring Programme (NAAQMP). Data were recorded at a **30-minute temporal resolution**, yielding approximately **17,280 observations per station** over the study period (January 2025 onward).

The dataset contains the following parameters:

| Variable | Symbol | Unit | Role |
|---|---|---|---|
| Timestamp | — | DD-MM-YYYY HH:MM | Temporal index |
| Fine Particulate Matter | PM₂.₅ | µg/m³ | **Forecast target** |
| Coarse Particulate Matter | PM₁₀ | µg/m³ | **Forecast target** |
| Wind Speed | WS | m/s | Predictor |
| Wind Direction | WD | degrees (°) | Predictor |
| Ambient Temperature | AT | °C | Predictor |
| Relative Humidity | RH | % | Predictor |

> **Design decision:** In contrast to earlier approaches that incorporated gas-phase precursors (NO, NO₂, SO₂, CO), this study deliberately restricts the predictor set to meteorological variables. This decision is motivated by (a) the wider availability of meteorological sensors compared to electrochemical gas analysers, (b) the goal of generalising the model to stations without gas monitoring infrastructure, and (c) the strong physical relationship between meteorology and particulate dispersion.

---

### 3.3 Data Preprocessing and Quality Control

Raw monitoring data frequently contain missing values arising from sensor faults, power failures, or scheduled maintenance. A three-stage imputation strategy was adopted to maximise data retention while minimising the introduction of artefacts:

**Stage 1 — Linear Interpolation:** Short data gaps (contiguous sequences of missing values ≤ 6 hours) were filled using linear interpolation between the nearest valid observations on either side.

**Stage 2 — Forward Fill (ffill):** Remaining leading-edge gaps were propagated forward from the last known valid reading.

**Stage 3 — Backward Fill (bfill):** Any residual gaps at the beginning of the record were filled by propagating the earliest available value backward.

All numeric fields were explicitly cast using `pd.to_numeric(..., errors='coerce')` to silently convert non-numeric sentinel values (e.g., the string `"None"` found in certain station exports) to `NaN` prior to imputation. Column-name heterogeneity between stations (e.g., `"Timestamp"` vs `"From Date"` used at the Raigarh station) was resolved programmatically through a column-mapping step applied during data ingestion.

---

### 3.4 Temporal Feature Engineering

Machine learning models applied to time-series data require explicit encoding of temporal dependencies. Two categories of engineered features were constructed for each city independently to prevent information leakage across station boundaries.

#### 3.4.1 Autoregressive Lag Features

Lagged values of both PM targets were computed to capture the short-term persistence characteristic of particulate pollution episodes:

| Feature | Description | Lag Offset |
|---|---|---|
| `PM2.5_lag_48p` | PM₂.₅ concentration 24 hours prior | 48 half-hour periods |
| `PM2.5_lag_96p` | PM₂.₅ concentration 48 hours prior | 96 half-hour periods |
| `PM10_lag_48p` | PM₁₀ concentration 24 hours prior | 48 half-hour periods |
| `PM10_lag_96p` | PM₁₀ concentration 48 hours prior | 96 half-hour periods |

The choice of 24 h and 48 h lags is consistent with established literature on particulate matter persistence in Indian urban environments, where pollution events commonly span one to two diurnal cycles.

#### 3.4.2 Rolling Meteorological Averages

To represent the slowly evolving background meteorological state, 7-day (336 half-hour periods) centred rolling means were computed for the three continuous meteorological predictors:

| Feature | Description |
|---|---|
| `AT_roll_7d` | 7-day rolling mean ambient temperature |
| `RH_roll_7d` | 7-day rolling mean relative humidity |
| `WS_roll_7d` | 7-day rolling mean wind speed |

Rolling averages smooth diurnal noise and provide the model with information about the prevailing meteorological regime (e.g., a sustained low-wind, high-humidity episode indicative of stagnation and pollution build-up).

The final engineered feature matrix for each station therefore contains **10 input features**: 4 raw meteorological readings (WS, WD, AT, RH) + 4 PM lag features + 3 rolling meteorological averages. Rows containing any `NaN` values after feature construction were discarded. Feature construction was performed city-by-city on sorted time-series data to preserve causal ordering.

---

### 3.5 Feature Normalisation

All input features were standardised using **Z-score normalisation** (zero mean, unit variance) via scikit-learn's `StandardScaler`. The scaler was fit exclusively on the training data of each city and subsequently persisted (`{City}_Scaler.pkl`) alongside the trained model for consistent transformation during inference. This per-city scaling ensures that the differing measurement scales and distributional properties of each station do not bias cross-city comparisons.

---

### 3.6 Machine Learning Model Architectures

Five supervised regression algorithms were benchmarked to identify the most accurate forecasting approach:

#### 3.6.1 Linear Regression (LR)
A baseline ordinary least-squares model that assumes a linear relationship between the input features and the target variable. While unlikely to capture the non-linear dynamics of atmospheric PM, it provides an interpretable lower bound for performance comparison.

#### 3.6.2 K-Nearest Neighbours Regression (KNN)
A non-parametric instance-based learning algorithm that predicts the target as the average of the *k* nearest training observations in feature space (default *k* = 5, Euclidean distance). KNN is capable of capturing local non-linearities but is sensitive to the curse of dimensionality and noisy features.

#### 3.6.3 Decision Tree Regression (DT)
A tree-structured model that recursively partitions the feature space into axis-aligned regions and predicts the mean target value within each region. Decision Trees are highly interpretable but prone to overfitting on training data, often yielding R² ≈ 1.0 on the training set with poor generalisation.

#### 3.6.4 Random Forest Regression (RF)
An ensemble of *B* = 50 independently trained decision trees, each built on a bootstrap sample of the training data and a random subset of features at each split. Predictions are averaged across all trees, substantially reducing variance compared to a single tree. RF achieved strong generalisation performance across all cities, with test-set R² values consistently in the range 0.93–0.96 and MAE values of 1.3–3.1 µg/m³ for PM₂.₅.

#### 3.6.5 Extreme Gradient Boosting (XGBoost)
A gradient-boosted ensemble method that builds trees sequentially, with each successive tree trained to correct the residual errors of its predecessors using a regularised second-order Taylor expansion of the loss function. XGBoost is widely recognised as the state-of-the-art algorithm for tabular regression tasks. In this study, *n_estimators* = 100 trees were used with default regularisation parameters. XGBoost achieved the highest overall R² scores on the full-dataset evaluation (0.948–0.990), outperforming all other algorithms and was therefore selected as the **production deployment model**.

---

### 3.7 Model Training Protocol

Separate models were trained for each combination of city and target variable (5 cities × 2 targets = **10 models per algorithm**). Given the sufficient volume of training data per station (~17,000+ observations after feature construction and NaN removal), all available data were used for training to maximise model accuracy for deployment. Model performance on the training set was used to produce the full-dataset R² benchmark reported in Section 4.

For each trained model, the fitted estimator and its corresponding `StandardScaler` were serialised using Python's `joblib` library and saved to the `exports/` directory following the naming convention:

```
exports/{City}_{Target}_BestModel.pkl    # e.g., exports/Raipur_PM25_BestModel.pkl
exports/{City}_Scaler.pkl
```

---

### 3.8 Evaluation Metrics

Model performance was quantified using three complementary metrics:

**Mean Absolute Error (MAE):**
$$\text{MAE} = \frac{1}{n}\sum_{i=1}^{n}|y_i - \hat{y}_i|$$
Represents the average magnitude of prediction error in the original units (µg/m³). MAE is robust to outliers and is easily interpretable in the context of air quality standards.

**Root Mean Squared Error (RMSE):**
$$\text{RMSE} = \sqrt{\frac{1}{n}\sum_{i=1}^{n}(y_i - \hat{y}_i)^2}$$
Penalises large errors more heavily than MAE due to the squared term, making it sensitive to occasional large prediction failures during pollution peaks.

**Coefficient of Determination (R²):**
$$R^2 = 1 - \frac{\sum_{i=1}^{n}(y_i - \hat{y}_i)^2}{\sum_{i=1}^{n}(y_i - \bar{y})^2}$$
Represents the proportion of variance in the target explained by the model, where R² = 1.0 indicates a perfect fit and R² = 0 indicates the model performs no better than predicting the mean.

---

### 3.9 Seasonal Stratified Analysis

Given the pronounced meteorological seasonality of the Indian subcontinent, model performance was additionally evaluated on a per-season basis using the standard Indian Meteorological Department (IMD) seasonal classification:

| Season | Months | Characteristics |
|---|---|---|
| **Winter** | December, January, February | Low temperatures, high humidity, stable atmosphere, fog events, elevated PM |
| **Pre-Monsoon** | March, April, May | Rising temperatures, low humidity, dust storms, moderate PM |
| **Monsoon** | June, July, August, September | High rainfall, strong winds, PM washout, low concentrations |
| **Post-Monsoon** | October, November | Rapidly changing conditions, onset of crop residue burning, rising PM |

For each season, a separate model was fitted on the corresponding seasonal subset of data (minimum 100 observations required per subset), and all five algorithms were evaluated. Results were aggregated into a pivot table (City × Season × Algorithm) with the best-performing algorithm automatically identified per stratum. This seasonal stratification reveals important insights into algorithm stability: some models (e.g., Decision Tree) achieve high R² in Winter (when PM is high and strongly autocorrelated) but degrade significantly during Monsoon (when PM patterns are more irregular and wind-driven).

---

### 3.10 Software and Reproducibility

All experiments were implemented in **Python 3.x** using the following open-source libraries:

| Library | Version (approx.) | Purpose |
|---|---|---|
| `pandas` | ≥ 2.0 | Data loading, preprocessing, feature engineering |
| `numpy` | ≥ 1.24 | Numerical operations |
| `scikit-learn` | ≥ 1.3 | LR, KNN, DT, RF, StandardScaler, metrics |
| `xgboost` | ≥ 2.0 | XGBoost regressor |
| `joblib` | ≥ 1.3 | Model serialisation |
| `matplotlib` | ≥ 3.7 | Forecast visualisation |
| `seaborn` | ≥ 0.13 | Statistical benchmark plots |

The complete pipeline is organised into four modular scripts:
- **`aqi_pipeline.py`** — Data ingestion, feature engineering, model training, and export
- **`forecast_test.py`** — Inference and 7-day forecast visualisation for any city/model combination
- **`benchmark_comparison.py`** — Full city-wise and algorithm-wise R² comparison
- **`seasonal_comparison.py`** — Season-stratified performance evaluation across all models and cities

---

### 3.11 Experimental Setup

The experiments were designed to evaluate numerical accuracy and computational efficiency across a heterogeneous industrial landscape.

#### 3.11.1 Computing Environment
All simulations and model training were executed on a workstation with the following specifications:
- **Processor:** AMD Ryzen 7 / Intel Core i7 equivalent
- **Memory:** 16 GB DDR4 RAM
- **Operating System:** Windows 10/11
- **Software Environment:** Python 3.10 virtual environment (`.venv`)

#### 3.11.2 Hyperparameter Configuration
To ensure a fair comparison, all models were initialised with parameters selected to balance model complexity and training time:

| Algorithm | Configuration / Hyperparameters |
|---|---|
| **Linear Regression** | Default (OLS) |
| **KNN** | `n_neighbors=5`, Weights: Uniform, Metric: Minkowski ($p=2$) |
| **Decision Tree** | `criterion='squared_error'`, Max Depth: Unconstrained |
| **Random Forest** | `n_estimators=50`, `random_state=42` |
| **XGBoost** | `n_estimators=100`, `learning_rate=0.1`, Max Depth: 6 |

#### 3.11.3 Training and Inference Workflow
1. **Training:** Models are trained per city on the complete available history to capture long-term trends.
2. **Serialisation:** Trained objects (Models + Scalers) are exported to binary formats to enable sub-millisecond inference.
3. **Forecasting (Test):** The saved models are re-loaded for real-time inference on the most recent 7-day window ($N=336$ time steps) to validate performance against the latest observed data.

---

### 3.12 Short-term (7-Day) Forecasting and Visualization

The final stage of the methodology involves the deployment of the trained models for short-term predictive analytics. A 7-day forecast horizon was selected as the primary testing window to evaluate model reliability across a full weekly cycle of industrial and urban activity.

#### 3.12.1 Forecasting Objective
The 7-day window ($H = 336$ time steps) provides a sufficient temporal buffer to observe:
- **Diurnal Variations:** Peak pollution levels typically observed during early morning and late evening (stagnation periods).
- **Weekly Patterns:** Variations in emissions between weekdays and weekends.
- **Persistence Dynamics:** The model's ability to maintain accuracy as the forecast horizon extends beyond the initial lag features.

#### 3.12.2 Inference and Validation Strategy
For any selected city and model algorithm, the pipeline executes the following steps:
1. **Recent Data Retrieval:** The latest $N$ observations are extracted from the station dataset.
2. **Feature Propagation:** Engineered features (24h/48h lags and 7-day rolling means) are generated for the test window.
3. **Scaled Inference:** Pre-trained weights are applied to the standardised feature matrix to generate predictions for PM₂.₅ and PM₁₀.

#### 3.12.3 Visualization and Comparative Reporting
To facilitate expert interpretation, results are presented through two distinct channels:
- **Time-Series Visualization:** A multi-panel plot overlaying "Actual" observations with "Forecasted" values. This allows for immediate visual inspection of the model's ability to capture peak magnitudes and timing.
- **High-Resolution Snapshot Tables:** A tabular comparison of the first 20 records in the forecast window, providing raw numerical data for side-by-side validation of error margins at specific timestamps.
