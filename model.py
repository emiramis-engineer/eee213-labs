import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sklearn
from sklearn.model_selection import train_test_split, KFold, cross_val_score, GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.inspection import permutation_importance

# 1. Load data
df = pd.read_excel("data/ENB2012_data.xlsx")
df.columns = [
    "Relative_Compactness", "Surface_Area", "Wall_Area", "Roof_Area",
    "Overall_Height", "Orientation", "Glazing_Area", "Glazing_Area_Dist",
    "Heating_Load", "Cooling_Load"
]

# Drop cooling load (we predict Heating_Load in kWh/m^2)
X_all = df.drop(columns=["Heating_Load", "Cooling_Load"])
y_all = df["Heating_Load"]

print("=== VERSIONS ===")
print(f"numpy: {np.__version__}, pandas: {pd.__version__}, sklearn: {sklearn.__version__}")

print("\n=== EDA ===")
print(f"Shape: {df.shape}")
print(f"Missing values: {df.isna().sum().sum()}")
print(f"Duplicates: {df.duplicated().sum()}")
print("\nTarget (Heating_Load, kWh/m^2) summary:")
print(y_all.describe().round(2))
print("\nCorrelations with Heating_Load:")
print(df.corr(numeric_only=True)["Heating_Load"].drop(["Heating_Load", "Cooling_Load"]).sort_values(ascending=False).round(3))

# 2. Train / Test split (80/20, random_state=0)
X_train, X_test, y_train, y_test = train_test_split(
    X_all, y_all, test_size=0.2, shuffle=True, random_state=0
)
print(f"\nTrain rows: {len(X_train)}, Test rows: {len(X_test)}")

cv = KFold(n_splits=5, shuffle=True, random_state=0)

# 3. Models & GridSearchCV
models = {}

# Dummy baseline
dummy = DummyRegressor(strategy="mean")
dummy_cv = -cross_val_score(dummy, X_train, y_train, cv=cv, scoring="neg_mean_absolute_error")
dummy.fit(X_train, y_train)
models["Dummy (mean)"] = (dummy, "—", dummy_cv)

# Linear Regression
lin = make_pipeline(StandardScaler(), LinearRegression())
lin_cv = -cross_val_score(lin, X_train, y_train, cv=cv, scoring="neg_mean_absolute_error")
lin.fit(X_train, y_train)
models["Linear Regression"] = (lin, "None", lin_cv)

# k-NN with GridSearchCV
knn_grid = {"kneighborsregressor__n_neighbors": [1, 3, 5, 7, 10, 15, 20]}
knn_search = GridSearchCV(
    make_pipeline(StandardScaler(), KNeighborsRegressor()),
    knn_grid, cv=cv, scoring="neg_mean_absolute_error"
).fit(X_train, y_train)
best_k = knn_search.best_params_["kneighborsregressor__n_neighbors"]
knn_best = knn_search.best_estimator_
knn_cv = -cross_val_score(knn_best, X_train, y_train, cv=cv, scoring="neg_mean_absolute_error")
models["k-NN"] = (knn_best, f"k={best_k} (grid: 1..20)", knn_cv)

# Random Forest with GridSearchCV
rf_grid = {"max_depth": [3, 5, 8, 12, 20]}
rf_search = GridSearchCV(
    RandomForestRegressor(n_estimators=200, random_state=0),
    rf_grid, cv=cv, scoring="neg_mean_absolute_error"
).fit(X_train, y_train)
best_d = rf_search.best_params_["max_depth"]
rf_best = rf_search.best_estimator_
rf_cv = -cross_val_score(rf_best, X_train, y_train, cv=cv, scoring="neg_mean_absolute_error")
models["Random Forest"] = (rf_best, f"max_depth={best_d} (grid: 3..20)", rf_cv)

print("\n=== RESULTS TABLE (Heating Load, kWh/m^2) ===")
for name, (model, params, cv_scores) in models.items():
    preds = model.predict(X_test)
    test_mae = mean_absolute_error(y_test, preds)
    test_rmse = root_mean_squared_error(y_test, preds)
    print(f"{name:18s} | {params:25s} | CV MAE: {cv_scores.mean():.3f} ± {cv_scores.std(ddof=1):.3f} | Test MAE: {test_mae:.3f} | Test RMSE: {test_rmse:.3f}")

# 4. Figure 1: Learning Curve (Linear vs Random Forest)
sizes = [50, 100, 200, 400, len(X_train)]
lin_tr, lin_te, rf_tr, rf_te = [], [], [], []
for s in sizes:
    Xs, ys = X_train.iloc[:s], y_train.iloc[:s]
    m_lin = make_pipeline(StandardScaler(), LinearRegression()).fit(Xs, ys)
    lin_tr.append(mean_absolute_error(ys, m_lin.predict(Xs)))
    lin_te.append(mean_absolute_error(y_test, m_lin.predict(X_test)))

    m_rf = RandomForestRegressor(n_estimators=200, max_depth=best_d, random_state=0).fit(Xs, ys)
    rf_tr.append(mean_absolute_error(ys, m_rf.predict(Xs)))
    rf_te.append(mean_absolute_error(y_test, m_rf.predict(X_test)))

plt.figure(figsize=(7, 4.5))
plt.plot(sizes, lin_te, "o-", label="Linear Regression (test)")
plt.plot(sizes, lin_tr, "o--", label="Linear Regression (train)")
plt.plot(sizes, rf_te, "s-", label=f"Random Forest, depth={best_d} (test)")
plt.plot(sizes, rf_tr, "s--", label=f"Random Forest, depth={best_d} (train)")
plt.xlabel("Training rows (count)")
plt.ylabel("MAE (kWh/m²)")
plt.title("Learning Curve: Linear Regression vs Random Forest")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("learning_curve.png", dpi=150)
plt.close()

# 5. Figure 2: Residual Analysis (Random Forest on test set vs Surface Area)
rf_preds = rf_best.predict(X_test)
residuals = y_test - rf_preds
plt.figure(figsize=(7, 4.5))
plt.scatter(X_test["Surface_Area"], residuals, alpha=0.7, edgecolors="k", linewidth=0.5)
plt.axhline(0, color="red", linestyle="--", linewidth=1.2)
plt.xlabel("Surface Area (m²)")
plt.ylabel("Residual: True - Predicted (kWh/m²)")
plt.title("Residual Analysis (Random Forest, Test Set)")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("residuals.png", dpi=150)
plt.close()

# 6. Figure 3: Permutation Importance (Random Forest, 10 repeats)
perm = permutation_importance(
    rf_best, X_test, y_test, n_repeats=10, random_state=0, scoring="neg_mean_absolute_error"
)
imp_df = pd.DataFrame({
    "Feature": X_test.columns,
    "MAE_Increase": perm.importances_mean,
    "Std": perm.importances_std
}).sort_values("MAE_Increase", ascending=True)

print("\n=== PERMUTATION IMPORTANCE (Random Forest, Test MAE Increase in kWh/m^2) ===")
for _, row in imp_df.iloc[::-1].iterrows():
    print(f"{row['Feature']:22s}: +{row['MAE_Increase']:.3f} ± {row['Std']:.3f} kWh/m^2")

plt.figure(figsize=(7, 4.5))
plt.barh(imp_df["Feature"], imp_df["MAE_Increase"], xerr=imp_df["Std"], capsize=3)
plt.xlabel("Increase in test MAE when feature is shuffled (kWh/m²)")
plt.title("Permutation Importance (Random Forest, 10 repeats)")
plt.grid(True, axis="x", alpha=0.3)
plt.tight_layout()
plt.savefig("permutation_importance.png", dpi=150)
plt.close()

print("\nSaved: learning_curve.png, residuals.png, permutation_importance.png")