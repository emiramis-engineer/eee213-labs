# Code, Reproducibility, and AI-Use Statement

[Home](index.md) | [Numerical](numerical.md) | [Model](model.md) | [Code](code.md)

## How to Reproduce Every Result

1. Clone the repository and install dependencies:

       git clone https://github.com/emiramis-engineer/eee213-labs.git
       cd eee213-labs
       pip install -r requirements.txt

2. Reproduce the numerical results (`numerical.md`):

       python numerical.py

3. Reproduce all ML metrics, tables, and figures (`model.md`):

       python model.py

   Running `python model.py` prints the exact EDA summary, 5-fold CV and test MAE/RMSE values, and permutation importance table, and regenerates `learning_curve.png`, `residuals.png`, and `permutation_importance.png`.

## AI-Use Statement

| Field | Details |
| :--- | :--- |
| **Tool and date** | Google Gemini, December 2026 |
| **Purpose** | Drafting the `model.py` scikit-learn pipeline (`GridSearchCV`, learning curve, residual plot, permutation importance) and structuring Markdown documentation (`model.md`, `index.md`, `code.md`). |
| **What was used** | Code templates for 5-fold cross-validation, `make_pipeline`, plotting scripts, and data card / abstract structure. |
| **How it was checked** | Executed `python model.py` locally in VS Code (`Python 3.15`); fixed missing `openpyxl` dependency via `pip install openpyxl`; verified that every number in `model.md` and `index.md` matches the exact terminal output and generated PNG figures. |
| **What was not used** | No unverified numbers or synthetic results were copied; all reported metrics come directly from local script execution. |
