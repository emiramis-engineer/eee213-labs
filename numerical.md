# Numerical Problem — Series RC Circuit Charging

**Navigation:** [Home](index.md) | [Numerical Problem](numerical.md) | [ML Model](model.md) | [Presentation](presentation.md) | [Code & Reproducibility](code.md)

---

## 1. Problem Statement
A series RC circuit with resistance `R` and capacitance `C` is driven by a constant DC step voltage `V_s = 5.0 V` starting from an uncharged capacitor (`v_C(0) = 0 V`). With time constant `tau = RC = 1.0 s`, the objective is to compute the transient capacitor voltage `v_C(t)` over `t in [0, 5.0] s` and evaluate the accuracy of numerical ODE solvers against the exact analytical solution.

## 2. Derivation (State Equation & Exact Solution)
Applying Kirchhoff's Voltage Law (KVL) around the loop gives:

    R * C * (dv_C / dt) + v_C(t) = V_s

Rearranging into first-order standard ODE form for Euler and RK4:

    dv_C / dt = (V_s - v_C(t)) / tau

Separating variables and integrating with `v_C(0) = 0 V` yields the exact analytical solution:

    v_C(t) = V_s * (1 - exp(-t / tau))

At `t = 5.0 s`, the exact capacitor voltage is `v_C(5) = 5 * (1 - e^-5) = 4.966310 V`.

## 3. Numerical Methods
Both solvers are implemented in `numerical.py` from `t = 0` to `t_end = 5.0 s` using uniform step sizes `h = 0.20, 0.10, 0.05 s`:
* **Explicit Euler (1st-order):** `v_{n+1} = v_n + h * f(t_n, v_n)`
* **Runge-Kutta 4th Order (RK4):** Weighted average of four slope evaluations (`k1, k2, k3, k4`) per step.
* **Convergence Criterion:** Absolute error `|v_exact(5) - v_num(5)|` decreases as `O(h)` for Euler (halving `h` halves error) and `O(h^4)` for RK4 (halving `h` reduces error by ~16x).

## 4. Results & Step-Size Verification

| Method | h (s) | v_C(5) (V) | Absolute Error (V) |
| :--- | :---: | :---: | :---: |
| Euler | 0.20 | 4.981111 | 1.48e-02 |
| Euler | 0.10 | 4.974231 | 7.92e-03 |
| Euler | 0.05 | 4.970397 | 4.09e-03 |
| RK4 | 0.20 | 4.966308 | 2.65e-06 |
| RK4 | 0.10 | 4.966310 | 1.53e-07 |
| RK4 | 0.05 | 4.966310 | 9.18e-09 |

![Series RC Circuit Charging Comparison](rc_charging.png)

## 5. Independent Verification
The numerical solvers are verified independently against the closed-form analytical solution `v_C(5) = 4.966310 V`. At `h = 0.05 s`, RK4 agrees with the exact solution to within `9.18e-09 V`, while Euler retains a `4.09e-03 V` error. Halving `h` from `0.20 s` to `0.10 s` reduces Euler error by `1.87x` (~1st order) and RK4 error by `17.3x` (~4th order), confirming correct implementation.

## 6. Physical Interpretation & Limitation
* **Physical Meaning:** After `5 * tau` (`5.0 s`), the capacitor reaches `99.33%` of the source voltage (`4.966 V` out of `5.0 V`), matching standard RC steady-state behavior.
* **Limitation:** The model assumes ideal, linear, time-invariant `R` and `C` components and neglects parasitic inductance, capacitor leakage current, and temperature-dependent drift.
