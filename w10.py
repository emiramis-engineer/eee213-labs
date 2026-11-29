import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold, cross_val_score
from sklearn.metrics import mean_absolute_error

# 1. Load data and apply exact Week 09 split
df = pd.read_csv("assets__data__eee213__ccpp.csv")
X = df[["AT", "V", "AP", "RH"]]
y = df["PE"]

X_train, X_test = X.iloc[:7654], X.iloc[7654:]
y_train, y_test = y.iloc[:7654], y.iloc[7654:]

# 2. 5-fold Cross-Validation on training rows only
cv = KFold(n_splits=5, shuffle=True, random_state=42)
depths = [5, 10, 15, 20, None]

best_depth = None
best_cv_mae = float("inf")
best_cv_std = None

print("=== 5-Fold Cross-Validation Results (Training Set Only) ===")
for d in depths:
    model = RandomForestRegressor(
        n_estimators=100, max_depth=d, random_state=42, n_jobs=-1
    )
    scores = -cross_val_score(
        model, X_train, y_train, cv=cv, scoring="neg_mean_absolute_error"
    )
    mean_mae = scores.mean()
    std_mae = scores.std()
    print(f"max_depth={str(d):>4} -> CV MAE: {mean_mae:.3f} +/- {std_mae:.3f} MW")
    if mean_mae < best_cv_mae:
        best_cv_mae = mean_mae
        best_cv_std = std_mae
        best_depth = d

print(f"\nChosen max_depth: {best_depth} (CV MAE: {best_cv_mae:.3f} +/- {best_cv_std:.3f} MW)")

# 3. Fit final model on all training rows and evaluate ONCE on test set
final_model = RandomForestRegressor(
    n_estimators=100, max_depth=best_depth, random_state=42, n_jobs=-1
)
final_model.fit(X_train, y_train)

train_mae = mean_absolute_error(y_train, final_model.predict(X_train))
test_mae = mean_absolute_error(y_test, final_model.predict(X_test))

print("\n=== Final Model Evaluation ===")
print(f"Training MAE: {train_mae:.3f} MW")
print(f"Test MAE:     {test_mae:.3f} MW")
