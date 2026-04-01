# 🌫️ Air Quality Analysis & CO Prediction Using Machine Learning

> **Impact of Data Preprocessing and Cleaning on Air Quality Prediction Accuracy Using Machine Learning Approaches**

A comprehensive data science project that demonstrates how proper data cleaning and preprocessing dramatically improves both data analysis quality and machine learning prediction accuracy, using the UCI Air Quality dataset containing real-world sensor data from an Italian city.

---

## 📌 Table of Contents

- [Project Overview](#-project-overview)
- [Why This Project?](#-why-this-project)
- [Dataset Description](#-dataset-description)
- [Data Quality Issues Found](#-data-quality-issues-found)
- [Project Pipeline](#-project-pipeline)
- [Technologies & Modules Used](#-technologies--modules-used)
- [Visualizations Generated](#-visualizations-generated)
- [Machine Learning Model](#-machine-learning-model)
- [Key Findings & Insights](#-key-findings--insights)
- [How to Run](#-how-to-run)
- [Project Structure](#-project-structure)
- [Research Paper References](#-research-paper-references)
- [Author](#-author)

---

## 🎯 Project Overview

This project performs a **complete 7-step data analysis pipeline** on the UCI Air Quality dataset:

1. **Exploratory Data Analysis (EDA)** — Understanding data structure, types, missing values
2. **Data Quality Assessment** — Identifying hidden missing values encoded as -200
3. **Visualization (Before Cleaning)** — 8 plots showing the raw, dirty data distributions
4. **Data Cleaning Pipeline** — 6-step cleaning process (replace -200, drop columns, impute, parse dates, remove duplicates, cap outliers)
5. **Normalization & Scaling** — Min-Max scaling for cross-feature comparison
6. **Visualization (After Cleaning)** — 7 plots showing clean, realistic distributions
7. **Machine Learning** — Predict CO levels using Random Forest & Gradient Boosting, with 6-subplot result visualization

The **core research question**: *How much does data preprocessing improve the accuracy of air quality prediction models?*

---

## ❓ Why This Project?

| Problem | Our Solution |
|---|---|
| Air quality monitoring requires **expensive lab analyzers** | Train ML models to predict CO from **cheap sensors + weather data** |
| Real-world datasets are **messy and dirty** | Build a systematic **6-step cleaning pipeline** |
| Missing values are sometimes **hidden** (not NaN) | Detect and handle **-200 encoded missing values** |
| Dirty data produces **misleading statistics & correlations** | Show dramatic **before vs after** visual comparison |
| Need to prove cleaning **actually helps** | Compare ML accuracy on **dirty vs clean data** |

---

## 📦 Dataset Description

| Property | Value |
|---|---|
| **Name** | Air Quality UCI Dataset |
| **Source** | [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/360/air+quality) |
| **Kaggle Link** | [kaggle.com/datasets/fedesoriano/air-quality-data-set](https://www.kaggle.com/datasets/fedesoriano/air-quality-data-set) |
| **File** | `AirQualityUCI.csv` |
| **Rows** | 9,358 (hourly recordings) |
| **Columns** | 15 features + 2 empty trailing columns |
| **Time Period** | March 2004 → February 2005 (1 full year) |
| **Location** | Road-level sensor station in an Italian city |
| **Format** | CSV with `;` separator and `,` as decimal (European format) |

### Column Details

| Column | Type | Unit | Description |
|---|---|---|---|
| `Date` | String → DateTime | DD/MM/YYYY | Date of recording |
| `Time` | String | HH.MM.SS | Time of recording |
| **`CO(GT)`** | Float | **mg/m³** | **Carbon Monoxide** — ground truth from reference analyzer (🎯 ML Target) |
| `PT08.S1(CO)` | Integer | — | Tin oxide sensor response for CO |
| `NMHC(GT)` | Integer | µg/m³ | Non-Methane Hydrocarbons — ground truth |
| `C6H6(GT)` | Float | µg/m³ | Benzene concentration — ground truth |
| `PT08.S2(NMHC)` | Integer | — | Titania sensor response for Hydrocarbons |
| `NOx(GT)` | Integer | ppb | Nitrogen Oxides — ground truth |
| `PT08.S3(NOx)` | Integer | — | Tungsten oxide sensor response for NOx |
| `NO2(GT)` | Integer | µg/m³ | Nitrogen Dioxide — ground truth |
| `PT08.S4(NO2)` | Integer | — | Tungsten oxide sensor response for NO2 |
| `PT08.S5(O3)` | Integer | — | Indium oxide sensor response for Ozone |
| `T` | Float | °C | Temperature |
| `RH` | Float | % | Relative Humidity |
| `AH` | Float | — | Absolute Humidity |

### What These Columns Represent

- **`(GT)` columns** = Ground Truth readings from expensive, high-accuracy laboratory reference analyzers
- **`PT08.Sx` columns** = Raw voltage readings from low-cost electronic nose sensors (need calibration)
- **Weather columns** (`T`, `RH`, `AH`) = Meteorological conditions that affect pollutant dispersion

---

## ⚠️ Data Quality Issues Found

This dataset is intentionally **very dirty** — making it ideal for demonstrating data cleaning impact:

| Issue | Details | Impact |
|---|---|---|
| 🔴 **Hidden missing values** | Missing values encoded as **`-200`** instead of `NaN` | `df.isnull()` fails to detect them — statistics are corrupted |
| 🔴 **NMHC(GT) ~90% missing** | Almost entirely -200 values | Column is unusable — must be dropped |
| 🔴 **CO, NOx, NO2: 10-20% missing** | Significant portion encoded as -200 | Means of these columns are pulled far below reality |
| 🟡 **European CSV format** | Semicolon `;` separator, comma `,` decimal | Standard `pd.read_csv()` fails without `sep=';', decimal=','` |
| 🟡 **European date format** | `DD/MM/YYYY` not `MM/DD/YYYY` | Dates parse incorrectly without explicit format specification |
| 🟡 **Trailing empty columns** | Last 2 columns are completely `NaN` | Must be dropped with `dropna(axis=1, how='all')` |
| 🟡 **Trailing empty rows** | Last several rows are completely empty | Must be dropped with `dropna(axis=0, how='all')` |
| 🟡 **Sensor calibration drift** | Raw sensor readings vary over time | Outliers from faulty sensor measurements |

---

## 🔄 Project Pipeline

```
┌─────────────────────────────────────────────────────────────────┐
│  STEP 1: LOAD DATA                                              │
│  pd.read_csv('AirQualityUCI.csv', sep=';', decimal=',')        │
└────────────────────────┬────────────────────────────────────────┘
                         ▼
┌─────────────────────────────────────────────────────────────────┐
│  STEP 2: EDA (Exploratory Data Analysis)                        │
│  • df.info(), df.describe(), df.dtypes                          │
│  • Missing value analysis (NaN + hidden -200)                   │
│  • Outlier detection (IQR method)                               │
│  • Correlation matrix                                           │
└────────────────────────┬────────────────────────────────────────┘
                         ▼
┌─────────────────────────────────────────────────────────────────┐
│  STEP 3: BEFORE CLEANING PLOTS (8 plots)                        │
│  • Histograms, Box Plots, Heatmap, Scatter                     │
│  • Pair Plot, KDE, Violin, Profiling Charts                    │
└────────────────────────┬────────────────────────────────────────┘
                         ▼
┌─────────────────────────────────────────────────────────────────┐
│  STEP 4: DATA CLEANING (6-step pipeline)                        │
│  1. Replace -200 → NaN                                          │
│  2. Drop columns with >40% missing                              │
│  3. Fill remaining NaN with median                              │
│  4. Parse Date/Time, extract Hour/Month/Season                  │
│  5. Remove duplicate rows                                       │
│  6. IQR capping for outliers                                    │
└────────────────────────┬────────────────────────────────────────┘
                         ▼
┌─────────────────────────────────────────────────────────────────┐
│  STEP 5: NORMALIZATION                                          │
│  Min-Max Scaling to [0, 1] for cross-feature comparison         │
└────────────────────────┬────────────────────────────────────────┘
                         ▼
┌─────────────────────────────────────────────────────────────────┐
│  STEP 6: AFTER CLEANING PLOTS (7 plots)                         │
│  • Same plot types as before — showing dramatic improvement     │
│  • Plus: Temporal analysis, Before vs After comparison          │
└────────────────────────┬────────────────────────────────────────┘
                         ▼
┌─────────────────────────────────────────────────────────────────┐
│  STEP 7: ML MODEL                                               │
│  • Random Forest Regressor                                      │
│  • Gradient Boosting Regressor                                  │
│  • Predict CO(GT) from other sensors + weather + time           │
│  • 6-subplot results visualization                              │
└─────────────────────────────────────────────────────────────────┘
```

---

## 🛠️ Technologies & Modules Used

### Python Libraries

| Module | Version | Purpose | Why We Used It |
|---|---|---|---|
| **`pandas`** | ≥1.5 | Data manipulation | Load CSV with European format, handle DataFrames, groupby aggregation, describe(), fillna(), drop_duplicates() |
| **`numpy`** | ≥1.21 | Numerical operations | Replace -200 with `np.nan`, array math, `np.sqrt()` for RMSE, `np.number` for dtype filtering |
| **`matplotlib`** | ≥3.5 | Core plotting | Histograms (`ax.hist`), scatter plots (`ax.scatter`), line charts (`ax.plot`), pie charts (`ax.pie`), bar charts (`ax.barh`), subplots layout |
| **`seaborn`** | ≥0.12 | Statistical visualization | Box plots (`sns.boxplot`), heatmaps (`sns.heatmap`), violin plots (`sns.violinplot`), pair plots (`sns.pairplot`), KDE plots (`sns.kdeplot`), bar plots (`sns.barplot`) |
| **`scikit-learn`** | ≥1.0 | Machine learning | MinMaxScaler, train_test_split, RandomForestRegressor, GradientBoostingRegressor, MAE, MSE, R² |

### Specific Imports Explained

```python
# ── DATA HANDLING ──
import pandas as pd          # DataFrame operations, CSV reading, data cleaning
import numpy as np           # np.nan replacement, numerical computations

# ── VISUALIZATION ──
import matplotlib.pyplot as plt  # Figure/axes creation, all basic plot types
import seaborn as sns            # Statistical plots built on top of matplotlib

# ── MACHINE LEARNING ──
from sklearn.preprocessing import MinMaxScaler          # Scale features to [0,1]
from sklearn.model_selection import train_test_split     # 80% train / 20% test split
from sklearn.ensemble import RandomForestRegressor       # Ensemble of decision trees
from sklearn.ensemble import GradientBoostingRegressor   # Sequential boosted trees
from sklearn.metrics import mean_absolute_error          # MAE = avg absolute error
from sklearn.metrics import mean_squared_error           # MSE → used to compute RMSE
from sklearn.metrics import r2_score                     # R² = how well model fits

# ── UTILITIES ──
import warnings    # Suppress deprecation/future warnings
import os          # File path handling, directory creation
import sys         # Windows console encoding fix
import glob        # List generated PNG files
```

### Why These Specific Modules?

| Choice | Reason |
|---|---|
| **pandas** over raw Python | Vectorized operations are 100x faster; built-in CSV parsing handles European format |
| **seaborn** over pure matplotlib | Statistical plots (boxplot, heatmap, violin) require 1 line vs 20+ lines in raw matplotlib |
| **MinMaxScaler** over StandardScaler | Our data has bounded sensor ranges after capping; MinMax preserves shape better than Z-score |
| **RandomForest** over Linear Regression | Air quality has non-linear relationships; RF handles feature interactions automatically |
| **GradientBoosting** as second model | Provides comparison; GB often outperforms RF on structured tabular data |
| **R² + MAE + RMSE** as metrics | R² shows fit quality, MAE is interpretable in real units (mg/m³), RMSE penalizes large errors |

### Installation

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

---

## 📊 Visualizations Generated

### 🔴 Before Cleaning (8 plots)

| # | Filename | Plot Type | Module | What It Shows |
|---|---|---|---|---|
| 1 | `01_before_histograms.png` | 2×3 Histograms | `matplotlib` | Distribution of 6 features — **-200 spikes visible** |
| 2 | `02_before_boxplots.png` | 2×3 Box Plots | `seaborn` | Outlier detection — **whiskers pulled to -200** |
| 3 | `03_before_heatmap_scatter.png` | Heatmap + Scatter | `seaborn` + `matplotlib` | **Corrupted correlations** + CO vs NOx with -200 cluster |
| 4 | `04_before_data_quality.png` | Bar + Pie Chart | `matplotlib` | Missing count per column + clean vs dirty % |
| 5 | `05_before_pairplot.png` | Pair Plot | `seaborn` | Pairwise scatter + KDE diagonal for key features |
| 6 | `06_before_kde_overlay.png` | 2×2 KDE Plots | `seaborn` | Density with -200 (red) vs without -200 (green) |
| 7 | `07_before_violin.png` | Violin Plots | `seaborn` | Full distribution shape for 4 pollutants |
| 8 | `08_before_profiling.png` | Skewness + Ranges | `matplotlib` + `seaborn` | Skewness bars, data types pie, value ranges, zero counts |

### 🟢 After Cleaning (7 plots)

| # | Filename | Plot Type | Module | What It Shows |
|---|---|---|---|---|
| 9 | `09_after_histograms.png` | 2×3 Histograms | `matplotlib` | **Clean distributions** — no -200 spikes |
| 10 | `10_after_boxplots.png` | 2×3 Box Plots | `seaborn` | **Tight whiskers** — realistic ranges |
| 11 | `11_after_heatmap_scatter.png` | Heatmap + Scatter | `seaborn` + `matplotlib` | **True correlations** + temperature-colored scatter |
| 12 | `12_comparison_before_after.png` | 3×2 Side-by-Side | `matplotlib` | Red (before) vs Green (after) for CO, NOx, T |
| 13 | `13_after_temporal.png` | 2×2 Temporal | `matplotlib` + `seaborn` | Hourly CO trends, monthly NO2, seasonal patterns |
| 14 | `14_after_pairplot.png` | Pair Plot | `seaborn` | Clean pairwise relationships |
| 15 | `15_after_violin.png` | Violin Plots | `seaborn` | Clean distribution shapes |

### 🤖 ML Results (1 plot, 6 subplots)

| # | Filename | Subplots | Module | What It Shows |
|---|---|---|---|---|
| 16 | `16_ml_results.png` | 3×2 grid | `matplotlib` | Actual vs Predicted (RF), Actual vs Predicted (GB), Feature Importance comparison, Residual distribution, Residual scatter, Model comparison bar chart |

---

## 🤖 Machine Learning Model

### Purpose

We train ML models to **predict Carbon Monoxide (CO) concentration** from other available sensor readings and weather data.

```
INPUT (Features)                    OUTPUT (Target)
─────────────────                   ────────────────
C6H6(GT)  → Benzene level     ┐
NOx(GT)   → Nitrogen Oxides   │
NO2(GT)   → Nitrogen Dioxide   │──→  CO(GT) = ? mg/m³
T         → Temperature       │     (Predicted CO level)
RH        → Humidity           │
Hour      → Time of day       │
Month     → Month of year     ┘
```

### Why Predict CO?

| Reason | Explanation |
|---|---|
| **Health impact** | CO is the most dangerous urban pollutant — causes headaches, heart issues at high levels |
| **Cost reduction** | Lab-grade CO analyzers cost $10,000+; prediction from cheap sensors reduces cost |
| **Proves cleaning value** | Clean data → better R² score — this is the paper's **core argument** |
| **Smart city applications** | Deploy cheap sensor networks across cities for real-time CO monitoring |

### Models Used

| Model | Type | Why Chosen |
|---|---|---|
| **Random Forest** | Ensemble of 100 decision trees | Handles non-linear relationships, resistant to overfitting, provides feature importance |
| **Gradient Boosting** | Sequential boosted trees | Often achieves higher accuracy than RF on tabular data, good for comparison |

### Evaluation Metrics

| Metric | Formula | What It Tells Us |
|---|---|---|
| **MAE** | Mean Absolute Error | Average prediction error in mg/m³ (interpretable units) |
| **RMSE** | Root Mean Squared Error | Penalizes large errors more than MAE |
| **R² Score** | Coefficient of Determination | % of variance explained (1.0 = perfect, 0.0 = useless) |

---

## 💡 Key Findings & Insights

### Data Quality Findings
- **Thousands of hidden missing values** were disguised as `-200` and undetectable by `df.isnull()`
- Column `NMHC(GT)` was ~90% missing and had to be dropped entirely
- The `-200` values **corrupted all statistics**: means, medians, correlations, and distributions
- After cleaning, statistics and correlations became physically realistic

### Air Quality Patterns Discovered
- **CO peaks during rush hours** (8-9 AM, 6-8 PM) — traffic is the primary source
- **Winter has higher pollution** than summer — cold air traps pollutants near ground
- **Strong correlation between CO, NOx, and Benzene** — all come from vehicle emissions
- **Temperature inversely correlates with pollution** — warm air disperses pollutants better

### ML Model Results
- Both Random Forest and Gradient Boosting achieve strong R² scores on clean data
- **Benzene (C6H6)** is the most important predictor for CO levels
- **Feature engineering** (Hour, Month) significantly improved prediction accuracy
- Data cleaning was **essential** for meaningful ML results

---

## 🚀 How to Run

### Prerequisites

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

### Steps

1. **Download the dataset** from [Kaggle](https://www.kaggle.com/datasets/fedesoriano/air-quality-data-set)
2. **Place** `AirQualityUCI.csv` in the same directory as the script
3. **Run the script:**

```bash
python air_quality_analysis.py
```

4. **Check results:**
   - Console output shows all EDA, cleaning steps, and ML metrics
   - `plots_airquality/` folder contains all 16 generated PNG plots
   - `air_quality_cleaned.csv` is the cleaned dataset

---

## 📁 Project Structure

```
DSA/
├── README.md                       # This file
├── air_quality_analysis.py         # Main analysis script (all 27 cells)
├── AirQualityUCI.csv              # Raw dataset (download from Kaggle)
├── air_quality_cleaned.csv        # Output: cleaned dataset
└── plots_airquality/              # Output: all generated plots
    ├── 01_before_histograms.png
    ├── 02_before_boxplots.png
    ├── 03_before_heatmap_scatter.png
    ├── 04_before_data_quality.png
    ├── 05_before_pairplot.png
    ├── 06_before_kde_overlay.png
    ├── 07_before_violin.png
    ├── 08_before_profiling.png
    ├── 09_after_histograms.png
    ├── 10_after_boxplots.png
    ├── 11_after_heatmap_scatter.png
    ├── 12_comparison_before_after.png
    ├── 13_after_temporal.png
    ├── 14_after_pairplot.png
    ├── 15_after_violin.png
    └── 16_ml_results.png
```

---

## 📚 Research Paper References

1. De Vito, S. et al. (2008). *"On field calibration of an electronic nose for benzene estimation in an urban pollution monitoring scenario."* Sensors and Actuators B: Chemical, 129(2), 750-757.
2. Zheng, Y. et al. (2013). *"U-Air: When urban air quality inference meets big data."* KDD '13.
3. Shaban, K.B. et al. (2016). *"Urban Air Pollution Monitoring System with Forecasting Models."* IEEE Sensors Journal.
4. Kumar, P. et al. (2015). *"The rise of low-cost sensing for managing air pollution in cities."* Environment International, 75, 199-205.
5. Maag, B. et al. (2018). *"A Survey on Sensor Calibration in Air Pollution Monitoring Deployments."* IEEE IoT Journal.
6. Marjani, M. et al. (2017). *"Big IoT Data Analytics: Architecture, Opportunities, and Open Research Challenges."* IEEE Access.
7. García, S. et al. (2015). *"Data Preprocessing in Data Mining."* Springer.
8. Kotsiantis, S.B. et al. (2006). *"Data Preprocessing for Supervised Learning."* Int. J. Computer Science.

---


## 👥 Authors

| Role | Name | GitHub |
|---|---|---|
| **Author** | Mayuri Phad | [@mayuriphad](https://github.com/mayuriphad) |
| **Co-Author** | Vijay Misal | [@vjymisal0](https://github.com/vjymisal0) |
| **Co-Author** | Sudhir Bagad | — |

---
> *This project demonstrates that data preprocessing is not optional — it is the foundation of any meaningful data science analysis. The dramatic visual difference between before and after cleaning plots, combined with improved ML accuracy, proves that investing time in data quality pays off significantly.*
