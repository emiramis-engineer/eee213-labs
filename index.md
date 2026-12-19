# EEE213 Scientific Programming — Term Project

**Author:** Emir Günenç  
**Department:** Electrical and Electronics Engineering, İzmir Kâtip Çelebi University  
**Navigation:** [Home](index.md) | [Numerical Problem](numerical.md) | [ML Model](model.md) | [Presentation](presentation.md) | [Code & Reproducibility](code.md)

---

## Abstract 1 — Numerical Problem (RC Circuit Charging)
* **Problem:** Predicting the transient capacitor voltage v_C(t) of a series RC circuit under a step input requires solving a first-order ordinary differential equation.
* **Method:** Explicit Euler and 4th-order Runge-Kutta (RK4) solvers were implemented in `numerical.py` and verified against the exact analytical solution across multiple step sizes.
* **Result:** RK4 agrees with the analytical solution to high precision and exhibits fourth-order convergence, while Euler exhibits first-order error scaling as step size decreases.
* **Limitation:** The model assumes ideal, linear, time-invariant R and C components and does not account for parasitic inductance or temperature-dependent component drift.

## Abstract 2 — Machine Learning Model (Building Heating Load)
* **Problem:** Estimating the heating load (`Heating_Load`, kWh/m²) of residential buildings from architectural parameters is a non-linear regression problem.
* **Method:** A Random Forest regressor (`max_depth=20`, selected by 5-fold cross-validation via `GridSearchCV`) was compared against a Dummy mean baseline, Linear Regression, and k-NN on 614 training rows from the UCI Energy Efficiency dataset (CC BY 4.0).
* **Result:** On 154 held-out test rows, Random Forest achieved a test MAE of 0.380 kWh/m² (RMSE 0.577 kWh/m²), compared to 9.572 kWh/m² for the Dummy baseline, 2.222 kWh/m² for Linear Regression, and 1.104 kWh/m² for k-NN.
* **Limitation:** The data come from Ecotect simulations of 12 building geometries under a single climate condition and require validation before use on real-world metered buildings.
## References
[1] A. Tsanas and A. Xifara, "Energy Efficiency," UCI Machine Learning Repository, 2012, doi: 10.24432/C51307.
[2] F. Pedregosa et al., "Scikit-learn: Machine Learning in Python," J. Mach. Learn. Res., vol. 12, pp. 2825–2830, 2011.
[3] C. R. Harris et al., "Array programming with NumPy," Nature, vol. 585, pp. 357–362, 2020.
[4] J. D. Hunter, "Matplotlib: A 2D graphics environment," Comput. Sci. Eng., vol. 9, no. 3, pp. 90–95, 2007.
