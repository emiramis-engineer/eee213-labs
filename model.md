# Machine Learning Model — Building Heating Load Prediction

[Home](index.md) | [Numerical](numerical.md) | [Model](model.md) | [Code](code.md)

## 1. Data Card

| Field | Details |
| :--- | :--- |
| **Creators and purpose** | A. Tsanas and A. Xifara (2012); predicting heating and cooling loads of residential buildings from architectural geometry. |
| **One row** | One simulated residential building configuration (Ecotect energy simulation). |
| **Size; missing values** | 768 rows × 10 columns (8 features, 2 targets); 0 missing values. |
| **Collection conditions** | 12 building shapes simulated in Ecotect under uniform material and climate assumptions (Athens, Greece). |
| **Known issues** | 0 exact duplicate rows; `Cooling_Load` is dropped so the task focuses on predicting `Heating_Load` (kWh/m²). |
| **Licence and citation** | CC BY 4.0, UCI Machine Learning Repository (`doi:10.24432/C51307`). |
| **Not suitable for** | Non-residential buildings, different climates, or real-world buildings with occupant behaviour variations without re-validation. |

## 2. Exploratory Data Analysis (EDA)

* **Shape and types:** 768 rows and 10 numeric columns; no categorical encoding required.
* **Missing values & duplicates:** 0 missing values and 0 duplicate rows found, so all 768 rows were retained.
* **Target selection:** `Heating_Load` (kWh/m²) is selected as the regression target; `Cooling_Load` is excluded to avoid target leakage.
* **Strongest correlations with `Heating_Load`:** `Overall_Height` (+0.889), `Roof_Area` (-0.862), `Surface_Area` (-0.658), and `Relative_Compactness` (+0.622). `Orientation` has near-zero linear correlation (-0.003).

## 3. Experimental Setup & Results

* **Split rule:** 80% training (614 rows) / 20% held-out test (154 rows), `shuffle=True`, `random_state=0`.
* **Validation:** 5-fold cross-validation (`KFold(n_splits=5, shuffle=True, random_state=0)`) on training rows only.
* **Pipeline:** `StandardScaler()` fitted inside `make_pipeline` for Linear Regression and k-NN to prevent data leakage. Hyperparameters selected via `GridSearchCV` using negative MAE.

| Model | Hyperparameters (chosen by CV) | CV MAE (kWh/m²) | Test MAE (kWh/m²) | Test RMSE (kWh/m²) |
| :--- | :--- | :---: | :---: | :---: |
| **Dummy (mean)** | — | 9.041 ± 0.135 | 9.572 | 10.528 |
| **Linear Regression** | None | 2.030 ± 0.084 | 2.222 | 3.178 |
| **k-NN** | `k=1` (grid: 1, 3, 5, 7, 10, 15, 20) | 1.048 ± 0.142 | 1.104 | 2.740 |
| **Random Forest** | `max_depth=20` (grid: 3, 5, 8, 12, 20; `n_estimators=200`) | **0.332 ± 0.027** | **0.380** | **0.577** |

## 4. Diagnostics

### Learning Curve
![Learning Curve](learning_curve.png)
*Figure 1. Learning curve comparing Linear Regression and Random Forest (`max_depth=20`) across 50 to 614 training rows; Linear Regression plateaus near 2.2 kWh/m² (high bias), whereas Random Forest continues to improve as more training rows are added. Data: UCI Energy Efficiency.*

### Residual Analysis
![Residual Analysis](residuals.png)
*Figure 2. Test-set residuals (true minus predicted `Heating_Load` in kWh/m²) of Random Forest plotted against `Surface_Area` (m²); errors remain centered around 0 kWh/m² across building sizes with isolated larger errors near specific discrete surface areas. Data: UCI Energy Efficiency.*

### Permutation Importance
![Permutation Importance](permutation_importance.png)
*Figure 3. Permutation importance for Random Forest on the 154 test rows (10 repeats); shuffling `Relative_Compactness` increases test MAE by +4.422 ± 0.298 kWh/m², followed by `Glazing_Area` (+2.458 ± 0.166 kWh/m²), while `Orientation` (+0.011 ± 0.004 kWh/m²) has negligible impact. Data: UCI Energy Efficiency.*

| Feature | Test MAE Increase (kWh/m²) |
| :--- | :---: |
| `Relative_Compactness` | +4.422 ± 0.298 |
| `Glazing_Area` | +2.458 ± 0.166 |
| `Roof_Area` | +1.764 ± 0.130 |
| `Surface_Area` | +1.560 ± 0.103 |
| `Overall_Height` | +1.525 ± 0.110 |
| `Wall_Area` | +1.361 ± 0.089 |
| `Glazing_Area_Dist` | +0.300 ± 0.043 |
| `Orientation` | +0.011 ± 0.004 |

## 5. Claim, Evidence, and Limitation

* **Claim:** Random Forest (`max_depth=20`) predicts residential building heating load with a test MAE of 0.380 kWh/m², outperforming both Linear Regression and k-NN.
* **Evidence:** Across 5-fold CV on 614 training rows, Random Forest achieves 0.332 ± 0.027 kWh/m² MAE, compared to 9.041 ± 0.135 kWh/m² for the Dummy baseline, 2.030 ± 0.084 kWh/m² for Linear Regression, and 1.048 ± 0.142 kWh/m² for k-NN; held-out test MAE is 0.380 kWh/m² (RMSE 0.577 kWh/m²).
* **Limitation:** The dataset comes from deterministic Ecotect simulations of 12 fixed building shapes in one climate, so the 0.380 kWh/m² error reflects simulated geometry and cannot be generalized to real buildings with noisy sensor measurements or different climates without external validation.
